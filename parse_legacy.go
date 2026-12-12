package kafkabatch

import (
	"encoding/binary"
	"fmt"
)

func parseLegacyFrame(frame []byte, start int64, opts Options) *Batch {
	outerOffset := int64(binary.BigEndian.Uint64(frame[0:8]))
	messageSize := int(binary.BigEndian.Uint32(frame[8:12]))
	message := frame[12:]
	magic := message[4]
	attributes := message[5]

	batch := &Batch{
		Start:               start,
		End:                 start + int64(len(frame)),
		FrameRange:          Range{Start: start, End: start + int64(len(frame))},
		BodyRange:           Range{Start: start + 12, End: start + int64(len(frame))},
		Magic:               int(magic),
		Version:             fmt.Sprintf("v%d", magic),
		Flags:               decodeFlags(int(magic), uint16(attributes)),
		DeclaredLength:      messageSize,
		DeclaredRecordCount: 1,
		Records:             []*Record{},
		Status:              StatusValid,
	}

	storedCRC := binary.BigEndian.Uint32(message[0:4])
	covered := &Range{Start: start + 16, End: start + int64(len(frame))}
	batch.Checksum = Checksum{
		Algorithm:    "crc32-ieee",
		Expected:     storedCRC,
		CoveredRange: covered,
		Checked:      opts.VerifyChecksums,
	}
	if opts.VerifyChecksums {
		batch.Checksum.Actual = crc32IEEE(message[4:])
		batch.Checksum.Valid = storedCRC == batch.Checksum.Actual
		if !batch.Checksum.Valid {
			batch.Status = StatusChecksumMismatch
			batch.Error = fmt.Sprintf("stored CRC32 %08x does not match computed %08x", storedCRC, batch.Checksum.Actual)
			return batch
		}
	} else {
		batch.Checksum.Valid = true
	}

	fixedHeaderSize := 6
	var timestamp int64 = -1
	if magic == 1 {
		fixedHeaderSize = 14
		timestamp = int64(binary.BigEndian.Uint64(message[6:14]))
		batch.BaseTimestamp = timestamp
		batch.MaxTimestamp = timestamp
	} else if magic != 0 {
		batch.Status = StatusInvalidHeader
		batch.Error = fmt.Sprintf("unknown legacy Kafka magic %d", magic)
		return batch
	}

	if len(message) < fixedHeaderSize+8 {
		batch.Status = StatusTruncated
		batch.Error = "legacy message fixed fields are incomplete"
		return batch
	}

	pos := fixedHeaderSize
	keySize := int32(binary.BigEndian.Uint32(message[pos : pos+4]))
	pos += 4
	if keySize >= 0 {
		if int(keySize) > len(message)-pos {
			batch.Status = StatusTruncated
			batch.Error = "legacy key extends beyond message"
			return batch
		}
		pos += int(keySize)
	}
	batch.HeaderRange = Range{Start: start, End: start + 12 + int64(pos)}

	valueSize := int32(binary.BigEndian.Uint32(message[pos : pos+4]))
	pos += 4
	var valueBytes []byte
	if valueSize >= 0 {
		if int(valueSize) > len(message)-pos {
			batch.Status = StatusTruncated
			batch.Error = "legacy value extends beyond message"
			return batch
		}
		valueBytes = message[pos : pos+int(valueSize)]
		pos += int(valueSize)
	}

	codec := batch.Flags.CompressionCodec
	if codec == 0 {
		if pos != len(message) {
			batch.Status = StatusRecordParseError
			batch.Error = "legacy message has trailing bytes after value"
			return batch
		}
		record := &Record{
			Index:       0,
			Offset:      outerOffset,
			Timestamp:   timestamp,
			Attributes:  attributes,
			Range:       batch.FrameRange,
			BodyRange:   batch.BodyRange,
			KeyLength:   int(keySize),
			ValueLength: int(valueSize),
			Accepted:    false,
		}
		if keySize >= 0 {
			keyStart := start + 12 + int64(fixedHeaderSize+4)
			keyRange := Range{Start: keyStart, End: keyStart + int64(keySize)}
			record.KeyRange = &keyRange
		}
		if valueSize >= 0 {
			valueStart := start + 12 + int64(fixedHeaderSize+8) + int64(maxInt32Abs(keySize))
			valueRange := Range{Start: valueStart, End: valueStart + int64(valueSize)}
			record.ValueRange = &valueRange
		}
		batch.Records = []*Record{record}
		batch.ParsedRecordCount = 1
		batch.BaseOffset = outerOffset
		batch.LastOffset = outerOffset
		return batch
	}

	decompressed, err := decompressBody(codec, valueBytes)
	if err != nil {
		batch.Status = StatusRecordParseError
		batch.Error = err.Error()
		return batch
	}

	records, lastInnerOffset, err := parseLegacyMessageSet(
		decompressed,
		outerOffset,
		magic,
		timestamp,
		batch.Flags.LogAppendTime,
		opts.VerifyChecksums,
	)
	if err != nil {
		batch.Status = StatusRecordParseError
		batch.Error = err.Error()
		return batch
	}
	batch.Records = records
	batch.ParsedRecordCount = len(records)
	batch.DeclaredRecordCount = len(records)
	batch.BaseOffset = records[0].Offset
	batch.LastOffset = records[len(records)-1].Offset
	_ = lastInnerOffset
	return batch
}

func parseLegacyMessageSet(
	data []byte,
	wrapperOffset int64,
	wrapperMagic byte,
	wrapperTimestamp int64,
	wrapperLogAppendTime bool,
	verifyChecksums bool,
) ([]*Record, int64, error) {
	var records []*Record
	pos := 0
	var lastInnerOffset int64

	for pos < len(data) {
		if len(data)-pos < 12 {
			return nil, 0, fmt.Errorf("nested MessageSet entry header is incomplete")
		}
		innerOffset := int64(binary.BigEndian.Uint64(data[pos : pos+8]))
		messageSize := int(binary.BigEndian.Uint32(data[pos+8 : pos+12]))
		if messageSize < 14 {
			return nil, 0, fmt.Errorf("nested MessageSet entry length %d is invalid", messageSize)
		}
		total := 12 + messageSize
		if total > len(data)-pos {
			return nil, 0, fmt.Errorf("nested MessageSet entry is truncated")
		}
		message := data[pos+12 : pos+total]
		if len(message) < 6 {
			return nil, 0, fmt.Errorf("nested legacy message header is incomplete")
		}
		storedCRC := binary.BigEndian.Uint32(message[0:4])
		if verifyChecksums && crc32IEEE(message[4:]) != storedCRC {
			return nil, 0, fmt.Errorf("nested legacy CRC32 mismatch at decompressed offset %d", pos)
		}
		magic := message[4]
		attributes := message[5]
		if magic != 0 && magic != 1 {
			return nil, 0, fmt.Errorf("nested legacy message has unknown magic %d", magic)
		}
		if attributes&compressionMask != 0 {
			return nil, 0, fmt.Errorf("nested legacy messages must be uncompressed")
		}

		fixedHeaderSize := 6
		timestamp := int64(-1)
		if magic == 1 {
			fixedHeaderSize = 14
			if len(message) < fixedHeaderSize+8 {
				return nil, 0, fmt.Errorf("nested V1 legacy message header is incomplete")
			}
			timestamp = int64(binary.BigEndian.Uint64(message[6:14]))
		}

		fieldPos := fixedHeaderSize
		keySize := int32(binary.BigEndian.Uint32(message[fieldPos : fieldPos+4]))
		fieldPos += 4
		var keyBytes []byte
		if keySize >= 0 {
			if int(keySize) > len(message)-fieldPos {
				return nil, 0, fmt.Errorf("nested legacy key is truncated")
			}
			keyBytes = message[fieldPos : fieldPos+int(keySize)]
			fieldPos += int(keySize)
		}

		valueSize := int32(binary.BigEndian.Uint32(message[fieldPos : fieldPos+4]))
		fieldPos += 4
		if valueSize >= 0 && int(valueSize) > len(message)-fieldPos {
			return nil, 0, fmt.Errorf("nested legacy value is truncated")
		}
		valueStartInMessage := fieldPos
		if valueSize >= 0 {
			fieldPos += int(valueSize)
		}
		if fieldPos != len(message) {
			return nil, 0, fmt.Errorf("decoded nested legacy fields do not consume the declared message")
		}

		record := &Record{
			Index:           len(records),
			Offset:          innerOffset,
			Timestamp:       timestamp,
			Attributes:      attributes,
			Range:           Range{Start: int64(pos), End: int64(pos + total)},
			BodyRange:       Range{Start: int64(pos + 12), End: int64(pos + total)},
			KeyLength:       int(keySize),
			ValueLength:     int(valueSize),
			CompressedInner: true,
			Accepted:        false,
		}
		if keySize >= 0 {
			keyStart := pos + 12 + fixedHeaderSize + 4
			keyRange := Range{Start: int64(keyStart), End: int64(keyStart + int(keySize))}
			record.KeyRange = &keyRange
			_ = keyBytes
		}
		if valueSize >= 0 {
			valueStart := pos + 12 + valueStartInMessage
			valueRange := Range{Start: int64(valueStart), End: int64(valueStart + int(valueSize))}
			record.ValueRange = &valueRange
		}
		records = append(records, record)
		lastInnerOffset = innerOffset
		pos += total
	}

	if len(records) == 0 {
		return nil, 0, fmt.Errorf("compressed legacy record set contains no messages")
	}

	if wrapperMagic == 1 {
		absoluteBase := int64(0)
		if wrapperOffset != 0 {
			if wrapperOffset < lastInnerOffset {
				return nil, 0, fmt.Errorf("invalid wrapper offset %d is below last inner offset %d", wrapperOffset, lastInnerOffset)
			}
			absoluteBase = wrapperOffset - lastInnerOffset
		}
		for _, record := range records {
			record.Offset += absoluteBase
			if wrapperLogAppendTime && wrapperTimestamp >= 0 {
				record.Timestamp = wrapperTimestamp
			}
		}
	}
	return records, lastInnerOffset, nil
}

func maxInt32Abs(value int32) int64 {
	if value < 0 {
		return 0
	}
	return int64(value)
}
