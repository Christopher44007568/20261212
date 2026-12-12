package kafkabatch

import (
	"encoding/binary"
	"fmt"
)

const v2FixedHeaderSize = 61

func parseV2Frame(frame []byte, start int64, opts Options) *Batch {
	batch := &Batch{
		Start:       start,
		End:         start + int64(len(frame)),
		FrameRange:  Range{Start: start, End: start + int64(len(frame))},
		HeaderRange: Range{Start: start, End: start + v2FixedHeaderSize},
		BodyRange:   Range{Start: start + v2FixedHeaderSize, End: start + int64(len(frame))},
		Magic:       2,
		Version:     "v2",
		Records:     []*Record{},
		Status:      StatusValid,
	}

	batch.BaseOffset = int64(binary.BigEndian.Uint64(frame[0:8]))
	batch.DeclaredLength = int(binary.BigEndian.Uint32(frame[8:12]))
	batch.PartitionLeaderEpoch = int32(binary.BigEndian.Uint32(frame[12:16]))
	storedCRC := binary.BigEndian.Uint32(frame[17:21])
	rawFlags := binary.BigEndian.Uint16(frame[21:23])
	batch.Flags = decodeFlags(2, rawFlags)
	batch.LastOffset = batch.BaseOffset + int64(int32(binary.BigEndian.Uint32(frame[23:27])))
	batch.BaseTimestamp = int64(binary.BigEndian.Uint64(frame[27:35]))
	batch.MaxTimestamp = int64(binary.BigEndian.Uint64(frame[35:43]))
	batch.ProducerID = int64(binary.BigEndian.Uint64(frame[43:51]))
	batch.ProducerEpoch = int16(binary.BigEndian.Uint16(frame[51:53]))
	batch.BaseSequence = int32(binary.BigEndian.Uint32(frame[53:57]))
	batch.DeclaredRecordCount = int(int32(binary.BigEndian.Uint32(frame[57:61])))

	covered := &Range{Start: start + 21, End: start + int64(len(frame))}
	batch.Checksum = Checksum{
		Algorithm:    "crc32c-castagnoli",
		Expected:     storedCRC,
		CoveredRange: covered,
		Checked:      opts.VerifyChecksums,
	}
	if opts.VerifyChecksums {
		batch.Checksum.Actual = crc32Castagnoli(frame[21:])
		batch.Checksum.Valid = storedCRC == batch.Checksum.Actual
		if !batch.Checksum.Valid {
			batch.Status = StatusChecksumMismatch
			batch.Error = fmt.Sprintf("stored CRC32C %08x does not match computed %08x", storedCRC, batch.Checksum.Actual)
			return batch
		}
	} else {
		batch.Checksum.Valid = true
	}

	if batch.DeclaredRecordCount < 0 {
		batch.Status = StatusRecordParseError
		batch.Error = "negative V2 record count"
		return batch
	}
	if len(frame) < v2FixedHeaderSize {
		batch.Status = StatusTruncated
		batch.Error = "V2 fixed header is incomplete"
		return batch
	}

	if err := parseV2Records(batch, frame[v2FixedHeaderSize:], start+v2FixedHeaderSize, batch.Flags.CompressionCodec); err != nil {
		batch.Status = StatusRecordParseError
		batch.Error = err.Error()
		return batch
	}
	batch.ParsedRecordCount = len(batch.Records)
	if batch.Flags.Control && len(batch.Records) > 0 {
		batch.ControlType = batch.Records[0].controlType
	}
	return batch
}

func parseV2Records(batch *Batch, body []byte, bodyBase int64, codec int) error {
	recordData := body
	coordinateBase := bodyBase
	compressed := codec != 0
	if compressed {
		decoded, err := decompressBody(codec, body)
		if err != nil {
			return err
		}
		recordData = decoded
		// Inner record ranges are coordinates in the decompressed sequence.
		coordinateBase = 0
	}

	pos := 0
	for index := 0; index < batch.DeclaredRecordCount; index++ {
		lengthStart := pos
		bodyLength, bodyStart, err := readZigzagVarint(recordData, pos)
		if err != nil {
			return fmt.Errorf("record %d length: %w", index, err)
		}
		if bodyLength < 0 || int(bodyLength) > len(recordData)-bodyStart {
			return fmt.Errorf("record %d body length %d extends beyond batch records", index, bodyLength)
		}
		recordEnd := bodyStart + int(bodyLength)
		record := &Record{
			Index:           index,
			Range:           Range{Start: coordinateBase + int64(lengthStart), End: coordinateBase + int64(recordEnd)},
			BodyRange:       Range{Start: coordinateBase + int64(bodyStart), End: coordinateBase + int64(recordEnd)},
			CompressedInner: compressed,
			Accepted:        false,
		}

		rp := bodyStart
		if rp >= recordEnd {
			return fmt.Errorf("record %d body is shorter than its attributes byte", index)
		}
		record.Attributes = recordData[rp]
		rp++

		timestampDelta, next, err := readZigzagVarlong(recordData, rp)
		if err != nil {
			return fmt.Errorf("record %d timestamp delta: %w", index, err)
		}
		rp = next
		record.TimestampDelta = timestampDelta
		record.Timestamp = batch.BaseTimestamp + timestampDelta

		offsetDelta, next, err := readZigzagVarint(recordData, rp)
		if err != nil {
			return fmt.Errorf("record %d offset delta: %w", index, err)
		}
		rp = next
		record.Offset = batch.BaseOffset + offsetDelta
		if batch.BaseSequence >= 0 {
			record.ProducerSequence = wrapKafkaSequence(batch.BaseSequence, offsetDelta)
		}

		keyLength, next, err := readZigzagVarint(recordData, rp)
		if err != nil {
			return fmt.Errorf("record %d key length: %w", index, err)
		}
		rp = next
		record.KeyLength = int(keyLength)
		var keyBytes []byte
		if keyLength >= 0 {
			if int(keyLength) > recordEnd-rp {
				return fmt.Errorf("record %d key extends beyond record body", index)
			}
			keyStart := rp
			keyEnd := rp + int(keyLength)
			keyRange := Range{Start: coordinateBase + int64(keyStart), End: coordinateBase + int64(keyEnd)}
			record.KeyRange = &keyRange
			keyBytes = recordData[keyStart:keyEnd]
			rp = keyEnd
		}

		valueLength, next, err := readZigzagVarint(recordData, rp)
		if err != nil {
			return fmt.Errorf("record %d value length: %w", index, err)
		}
		rp = next
		record.ValueLength = int(valueLength)
		if valueLength >= 0 {
			if int(valueLength) > recordEnd-rp {
				return fmt.Errorf("record %d value extends beyond record body", index)
			}
			valueStart := rp
			valueEnd := rp + int(valueLength)
			valueRange := Range{Start: coordinateBase + int64(valueStart), End: coordinateBase + int64(valueEnd)}
			record.ValueRange = &valueRange
			rp = valueEnd
		}

		headerCount, next, err := readZigzagVarint(recordData, rp)
		if err != nil {
			return fmt.Errorf("record %d header count: %w", index, err)
		}
		rp = next
		if headerCount < 0 || headerCount > int64(recordEnd-rp) {
			return fmt.Errorf("record %d has invalid header count %d", index, headerCount)
		}

		for headerIndex := int64(0); headerIndex < headerCount; headerIndex++ {
			keyLen, next, err := readZigzagVarint(recordData, rp)
			if err != nil {
				return fmt.Errorf("record %d header %d key length: %w", index, headerIndex, err)
			}
			rp = next
			if keyLen < 0 || int(keyLen) > recordEnd-rp {
				return fmt.Errorf("record %d header %d key is truncated", index, headerIndex)
			}
			keyStart := rp
			keyEnd := rp + int(keyLen)
			headerKey := string(recordData[keyStart:keyEnd])
			keyRange := Range{Start: coordinateBase + int64(keyStart), End: coordinateBase + int64(keyEnd)}
			rp = keyEnd

			valueLen, next, err := readZigzagVarint(recordData, rp)
			if err != nil {
				return fmt.Errorf("record %d header %d value length: %w", index, headerIndex, err)
			}
			rp = next
			header := Header{Key: headerKey, KeyRange: keyRange, ValueLength: int(valueLen)}
			if valueLen >= 0 {
				if int(valueLen) > recordEnd-rp {
					return fmt.Errorf("record %d header %d value is truncated", index, headerIndex)
				}
				valueStart := rp
				valueEnd := rp + int(valueLen)
				valueRange := Range{Start: coordinateBase + int64(valueStart), End: coordinateBase + int64(valueEnd)}
				header.ValueRange = &valueRange
				rp = valueEnd
			}
			record.Headers = append(record.Headers, header)
		}

		if rp != recordEnd {
			return fmt.Errorf("record %d fields consume %d bytes but declared body ends at %d", index, rp-bodyStart, bodyLength)
		}
		if index == 0 && batch.Flags.Control {
			record.controlType = decodeControlType(keyBytes)
		}
		batch.Records = append(batch.Records, record)
		pos = recordEnd
	}

	if pos != len(recordData) {
		return fmt.Errorf("record count ended at %d but %d trailing bytes remain", pos, len(recordData)-pos)
	}
	return nil
}

func varintWidth(b []byte, pos int) int {
	start := pos
	for pos < len(b) {
		c := b[pos]
		pos++
		if c&0x80 == 0 {
			return pos - start
		}
	}
	return 0
}

func wrapKafkaSequence(base int32, delta int64) int64 {
	if base < 0 {
		return -1
	}
	return int64((int64(base) + delta) & 0x7fffffff)
}
