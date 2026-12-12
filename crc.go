package kafkabatch

import "hash/crc32"

var crc32cTable = crc32.MakeTable(crc32.Castagnoli)
var crc32IEEE_TABLE = crc32.MakeTable(crc32.IEEE)

func crc32Castagnoli(data []byte) uint32 {
	return crc32.Checksum(data, crc32cTable)
}

func crc32IEEE(data []byte) uint32 {
	return crc32.Checksum(data, crc32IEEE_TABLE)
}
