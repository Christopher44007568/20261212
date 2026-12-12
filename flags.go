package kafkabatch

const (
	compressionMask     = 0x0007
	timestampTypeMask   = 0x0008
	transactionalMaskV2 = 0x0010
	controlMaskV2       = 0x0020
	deleteHorizonMaskV2 = 0x0040
)

func compressionName(codec int) string {
	switch codec {
	case 0:
		return "none"
	case 1:
		return "gzip"
	case 2:
		return "snappy"
	case 3:
		return "lz4"
	case 4:
		return "zstd"
	default:
		return "unknown"
	}
}

func decodeFlags(magic int, raw uint16) Flags {
	codec := int(raw & compressionMask)
	flags := Flags{
		Raw:              raw,
		CompressionCodec: codec,
		Compression:      compressionName(codec),
		TimestampType:    "create",
	}

	if magic == 0 {
		flags.TimestampType = "none"
		return flags
	}

	flags.LogAppendTime = raw&timestampTypeMask != 0
	if flags.LogAppendTime {
		flags.TimestampType = "log_append"
	}

	if magic == 2 {
		flags.Transactional = raw&transactionalMaskV2 != 0
		flags.Control = raw&controlMaskV2 != 0
		flags.DeleteHorizonSet = raw&deleteHorizonMaskV2 != 0
	}
	return flags
}

// controlTypeName returns the common transaction-control name. The numeric
// type is retained because Kafka's schema has evolved across releases.
func controlTypeName(typeID int16) string {
	switch typeID {
	case 0:
		// Classic transaction control markers use 0 for COMMIT.
		return "commit"
	case 1:
		// Classic transaction control markers use 1 for ABORT.
		return "abort"
	case 2:
		return "leader_change"
	case 3:
		return "snapshot_header"
	case 4:
		return "snapshot_footer"
	case 5:
		return "kraft_version"
	case 6:
		return "kraft_voters"
	default:
		return "unknown"
	}
}

func decodeControlType(key []byte) string {
	if len(key) < 4 {
		return "unknown"
	}
	version := int16(uint16(key[0])<<8 | uint16(key[1]))
	typeID := int16(uint16(key[2])<<8 | uint16(key[3]))
	return controlTypeName(typeID) + "@v" + formatInt64(int64(version))
}
