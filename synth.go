package kafkabatch

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"math/rand"
)

// HeaderSpec is one synthetic record header.
type HeaderSpec struct {
	Key   string
	Value []byte
}

// RecordSpec is a version-2 record before envelope encoding.
type RecordSpec struct {
	Attributes     byte
	TimestampDelta int64
	OffsetDelta    int64
	Key            []byte
	Value          []byte
	Headers        []HeaderSpec
}

// EncodeV2Record encodes one record including its zigzag body-length prefix.
func EncodeV2Record(spec RecordSpec) []byte {
	body := make([]byte, 0, 64+len(spec.Key)+len(spec.Value))
	body = append(body, spec.Attributes)
	body = appendZigzagVarlong(body, spec.TimestampDelta)
	body = appendZigzagVarint(body, spec.OffsetDelta)

	if spec.Key == nil {
		body = appendZigzagVarint(body, -1)
	} else {
		body = appendZigzagVarint(body, int64(len(spec.Key)))
		body = append(body, spec.Key...)
	}
	if spec.Value == nil {
		body = appendZigzagVarint(body, -1)
	} else {
		body = appendZigzagVarint(body, int64(len(spec.Value)))
		body = append(body, spec.Value...)
	}

	body = appendZigzagVarint(body, int64(len(spec.Headers)))
	for _, header := range spec.Headers {
		key := []byte(header.Key)
		body = appendZigzagVarint(body, int64(len(key)))
		body = append(body, key...)
		if header.Value == nil {
			body = appendZigzagVarint(body, -1)
		} else {
			body = appendZigzagVarint(body, int64(len(header.Value)))
			body = append(body, header.Value...)
		}
	}

	record := appendZigzagVarint(nil, int64(len(body)))
	return append(record, body...)
}

// V2BatchConfig describes the fixed V2 batch header.
type V2BatchConfig struct {
	BaseOffset       int64
	LastOffsetDelta  int32
	Attributes       uint16
	PartitionEpoch   int32
	ProducerID       int64
	ProducerEpoch    int16
	BaseSequence     int32
	BaseTimestamp    int64
	MaxTimestamp     int64
	CompressionCodec int
}

// BuildV2Batch builds a checksum-correct magic-2 RecordBatch.
func BuildV2Batch(config V2BatchConfig, records []RecordSpec) []byte {
	encodedRecords := make([]byte, 0)
	for _, record := range records {
		encodedRecords = append(encodedRecords, EncodeV2Record(record)...)
	}

	payload := encodedRecords
	if config.CompressionCodec == 1 {
		var compressed bytes.Buffer
		writer := gzip.NewWriter(&compressed)
		_, _ = writer.Write(encodedRecords)
		_ = writer.Close()
		payload = compressed.Bytes()
	}

	frame := make([]byte, v2FixedHeaderSize+len(payload))
	binary.BigEndian.PutUint64(frame[0:8], uint64(config.BaseOffset))
	binary.BigEndian.PutUint32(frame[12:16], uint32(config.PartitionEpoch))
	frame[16] = 2
	binary.BigEndian.PutUint16(frame[21:23], config.Attributes)
	binary.BigEndian.PutUint32(frame[23:27], uint32(config.LastOffsetDelta))
	binary.BigEndian.PutUint64(frame[27:35], uint64(config.BaseTimestamp))
	binary.BigEndian.PutUint64(frame[35:43], uint64(config.MaxTimestamp))
	binary.BigEndian.PutUint64(frame[43:51], uint64(config.ProducerID))
	binary.BigEndian.PutUint16(frame[51:53], uint16(config.ProducerEpoch))
	binary.BigEndian.PutUint32(frame[53:57], uint32(config.BaseSequence))
	binary.BigEndian.PutUint32(frame[57:61], uint32(len(records)))
	copy(frame[v2FixedHeaderSize:], payload)

	lengthField := uint32(len(frame) - 12)
	binary.BigEndian.PutUint32(frame[8:12], lengthField)
	crc := crc32Castagnoli(frame[21:])
	binary.BigEndian.PutUint32(frame[17:21], crc)
	return frame
}

// BuildLegacyEntry builds one magic-0 or magic-1 MessageSet entry with a
// correct legacy CRC32-IEEE checksum.
func BuildLegacyEntry(offset int64, magic byte, attributes byte, timestamp int64, key, value []byte) []byte {
	message := make([]byte, 0, 24+len(key)+len(value))
	message = append(message, 0, 0, 0, 0) // CRC placeholder.
	message = append(message, magic, attributes)
	if magic == 1 {
		var timestampBytes [8]byte
		binary.BigEndian.PutUint64(timestampBytes[:], uint64(timestamp))
		message = append(message, timestampBytes[:]...)
	}

	if key == nil {
		var negativeLength [4]byte
		binary.BigEndian.PutUint32(negativeLength[:], 0xffffffff)
		message = append(message, negativeLength[:]...)
	} else {
		var lengthBytes [4]byte
		binary.BigEndian.PutUint32(lengthBytes[:], uint32(len(key)))
		message = append(message, lengthBytes[:]...)
		message = append(message, key...)
	}
	if value == nil {
		var negativeLength [4]byte
		binary.BigEndian.PutUint32(negativeLength[:], 0xffffffff)
		message = append(message, negativeLength[:]...)
	} else {
		var lengthBytes [4]byte
		binary.BigEndian.PutUint32(lengthBytes[:], uint32(len(value)))
		message = append(message, lengthBytes[:]...)
		message = append(message, value...)
	}

	binary.BigEndian.PutUint32(message[0:4], crc32IEEE(message[4:]))
	frame := make([]byte, 12+len(message))
	binary.BigEndian.PutUint64(frame[0:8], uint64(offset))
	binary.BigEndian.PutUint32(frame[8:12], uint32(len(message)))
	copy(frame[12:], message)
	return frame
}

// GzipBytes compresses bytes with the standard gzip codec used by Kafka.
func GzipBytes(input []byte) []byte {
	var buffer bytes.Buffer
	writer := gzip.NewWriter(&buffer)
	_, _ = writer.Write(input)
	_ = writer.Close()
	return buffer.Bytes()
}

// BuildSyntheticStream creates a deterministic mixed stream containing empty
// batches, control batches, V2 records, gzip-compressed V2 records and legacy
// V0/V1 batches. It advances Kafka offsets and timestamps consistently.
func BuildSyntheticStream(targetBytes int64, seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	var stream bytes.Buffer
	nextOffset := int64(0)
	nextTimestamp := int64(1765000000000)
	producerSequence := int32(0)

	writeV2 := func(count int, codec int, control bool, empty bool) {
		records := make([]RecordSpec, 0, count)
		maxTimestamp := nextTimestamp
		for i := 0; i < count; i++ {
			timestampDelta := int64(i) * 10
			maxTimestamp = nextTimestamp + timestampDelta
			key := []byte("partition-key")
			valueLength := 24 + rng.Intn(420)
			value := make([]byte, valueLength)
			_, _ = rng.Read(value)
			records = append(records, RecordSpec{
				TimestampDelta: timestampDelta,
				OffsetDelta:    int64(i),
				Key:            key,
				Value:          value,
				Headers: []HeaderSpec{{
					Key:   "trace",
					Value: []byte("kafka"),
				}},
			})
		}
		attributes := uint16(codec & 0x0007)
		if control {
			attributes |= controlMaskV2 | transactionalMaskV2
			records = []RecordSpec{{
				Key:   []byte{0, 0, 0, 1},
				Value: []byte{0, 0, 0, 3},
			}}
			count = 1
			maxTimestamp = nextTimestamp
		}
		if empty {
			records = nil
			count = 0
			maxTimestamp = nextTimestamp
		}
		batch := BuildV2Batch(V2BatchConfig{
			BaseOffset:       nextOffset,
			LastOffsetDelta:  int32(maxInt(count-1, 0)),
			Attributes:       attributes,
			ProducerID:       2000 + rng.Int63n(100),
			ProducerEpoch:    1 + int16(rng.Intn(10)),
			BaseSequence:     producerSequence,
			BaseTimestamp:    nextTimestamp,
			MaxTimestamp:     maxTimestamp,
			CompressionCodec: codec,
		}, records)
		_, _ = stream.Write(batch)
		if !empty {
			nextOffset += int64(count)
			nextTimestamp += int64(count)*10 + 1
			producerSequence += int32(count)
		}
	}

	writeLegacyV0 := func() {
		key := []byte("legacy-v0-key")
		value := make([]byte, 32+rng.Intn(300))
		_, _ = rng.Read(value)
		_, _ = stream.Write(BuildLegacyEntry(nextOffset, 0, 0, -1, key, value))
		nextOffset++
	}

	writeLegacyV1 := func(compressed bool) {
		if !compressed {
			key := []byte("legacy-v1-key")
			value := make([]byte, 32+rng.Intn(300))
			_, _ = rng.Read(value)
			_, _ = stream.Write(BuildLegacyEntry(nextOffset, 1, 0, nextTimestamp, key, value))
			nextOffset++
			nextTimestamp += 11
			return
		}

		innerCount := 4
		nested := bytes.Buffer{}
		for i := 0; i < innerCount; i++ {
			value := make([]byte, 24+rng.Intn(160))
			_, _ = rng.Read(value)
			entry := BuildLegacyEntry(
				int64(i), 1, 0, nextTimestamp+int64(i)*10,
				[]byte("legacy-compressed"), value,
			)
			_, _ = nested.Write(entry)
		}
		compressedValue := GzipBytes(nested.Bytes())
		wrapper := BuildLegacyEntry(nextOffset+int64(innerCount-1), 1, 1, nextTimestamp, nil, compressedValue)
		_, _ = stream.Write(wrapper)
		nextOffset += int64(innerCount)
		nextTimestamp += int64(innerCount)*10 + 1
	}

	group := 0
	for int64(stream.Len()) < targetBytes {
		group++
		writeV2(0, 0, false, true) // Empty batch at the current offset.
		writeV2(1, 0, true, false) // Control marker occupies one offset.
		writeV2(8, 0, false, false)
		writeV2(8, 1, false, false)
		writeLegacyV0()
		writeLegacyV1(false)
		writeLegacyV1(true)
		writeV2(16, 0, false, false)
		writeV2(16, 0, false, false)
		if group%3 == 0 {
			writeV2(4, 1, false, false)
		}
	}
	return stream.Bytes()
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
