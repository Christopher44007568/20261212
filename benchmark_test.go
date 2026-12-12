package kafkabatch

import "testing"

func BenchmarkParseSynthetic1MiB(b *testing.B) {
	data := BuildSyntheticStream(1<<20, 7)
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		processor := NewProcessor(WithChecksums(true))
		Scan(data, processor)
		if processor.Summary().SubmittedRecords == 0 {
			b.Fatal("no records parsed")
		}
	}
}

func BenchmarkParseSynthetic64MiB(b *testing.B) {
	if testing.Short() {
		b.Skip("skipping 64 MiB benchmark in short mode")
	}
	data := BuildSyntheticStream(64<<20, 8)
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		processor := NewProcessor(WithChecksums(true))
		Scan(data, processor)
		if processor.Summary().SubmittedRecords == 0 {
			b.Fatal("no records parsed")
		}
	}
}
