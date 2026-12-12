package kafkabatch

import "errors"

var errVarintOverflow = errors.New("kafka varint overflow")

// readZigzagVarint reads Kafka's signed varint. Record lengths and field
// lengths use this encoding, including -1 for nullable fields.
func readZigzagVarint(b []byte, pos int) (value int64, next int, err error) {
	var raw uint64
	var shift uint
	for i := 0; i < 5; i++ {
		if pos >= len(b) {
			return 0, pos, ErrTruncated
		}
		c := b[pos]
		pos++
		if i == 4 && c > 0x0f {
			return 0, pos, errVarintOverflow
		}
		raw |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			return int64((raw >> 1) ^ uint64(-int64(raw&1))), pos, nil
		}
		shift += 7
	}
	return 0, pos, errVarintOverflow
}

// readZigzagVarlong reads Kafka's signed 64-bit varlong used by timestamp
// deltas.
func readZigzagVarlong(b []byte, pos int) (value int64, next int, err error) {
	var raw uint64
	var shift uint
	for i := 0; i < 10; i++ {
		if pos >= len(b) {
			return 0, pos, ErrTruncated
		}
		c := b[pos]
		pos++
		if i == 9 && c > 0x01 {
			return 0, pos, errVarintOverflow
		}
		raw |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			return int64((raw >> 1) ^ uint64(-int64(raw&1))), pos, nil
		}
		shift += 7
	}
	return 0, pos, errVarintOverflow
}

func appendZigzagVarint(buf []byte, value int64) []byte {
	raw := uint64((value << 1) ^ (value >> 63))
	for raw >= 0x80 {
		buf = append(buf, byte(raw)|0x80)
		raw >>= 7
	}
	return append(buf, byte(raw))
}

func appendZigzagVarlong(buf []byte, value int64) []byte {
	return appendZigzagVarint(buf, value)
}
