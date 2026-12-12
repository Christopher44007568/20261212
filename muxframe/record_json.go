package muxframe

import (
	"encoding/json"
	"strings"
)

type jsonRange [2]int64
type jsonConnection struct {
	ID                 string `json:"id"`
	Protocol           string `json:"protocol"`
	FlowControlVersion int    `json:"flow_control_version"`
}
type jsonError struct {
	Kind   string `json:"kind"`
	Offset int64  `json:"offset"`
}

const TypeDataName = "DATA"

func (r Record) MarshalJSON() ([]byte, error) {
	var builder strings.Builder
	builder.WriteByte('{')
	writeJSONField(&builder, "seq", r.Seq, true)
	writeJSONField(&builder, "connection", jsonConnection(r.Connection), false)
	writeJSONField(&builder, "accepted", r.Accepted, false)
	writeJSONField(&builder, "frame_offset", r.FrameOffset, false)
	writeJSONField(&builder, "header_range", jsonRange(r.HeaderRange), false)
	writeJSONField(&builder, "frame_type", r.FrameType, false)
	writeJSONField(&builder, "frame_type_code", r.FrameTypeCode, false)
	writeJSONField(&builder, "flags", r.Flags, false)
	writeJSONField(&builder, "stream_id", r.StreamID, false)
	writeJSONField(&builder, "stream_state", r.StreamState, false)
	writeJSONField(&builder, "closed", r.Closed, false)
	if r.CloseReason != "" && r.FrameType == TypeDataName {
		writeJSONField(&builder, "close_reason", r.CloseReason, false)
	}
	writeJSONField(&builder, "payload_range", jsonRange(r.PayloadRange), false)
	if r.HeaderBlockRange != nil {
		writeJSONField(&builder, "header_block_range", jsonRange(*r.HeaderBlockRange), false)
	}
	writeJSONField(&builder, "header_block_length", r.HeaderBlockLength, false)
	if r.DataRange != nil {
		writeJSONField(&builder, "data_range", jsonRange(*r.DataRange), false)
	}
	if r.PaddingLength != nil {
		writeJSONField(&builder, "padding_length", *r.PaddingLength, false)
	}
	if r.PriorityStreamID != nil {
		writeJSONField(&builder, "priority_stream_id", *r.PriorityStreamID, false)
	}
	if r.PriorityWeight != nil {
		writeJSONField(&builder, "priority_weight", *r.PriorityWeight, false)
	}
	if r.HeadersEndHeaders {
		writeJSONField(&builder, "headers_end_headers", r.HeadersEndHeaders, false)
	}
	if r.CloseReason != "" && r.FrameType != TypeDataName {
		writeJSONField(&builder, "close_reason", r.CloseReason, false)
	}
	if r.WindowIncrement != nil {
		writeJSONField(&builder, "window_increment", *r.WindowIncrement, false)
	}
	if r.WindowRange != nil {
		writeJSONField(&builder, "window_range", jsonRange(*r.WindowRange), false)
	}
	if r.WindowBefore != nil {
		writeJSONField(&builder, "window_before", *r.WindowBefore, false)
	}
	if r.WindowAfter != nil {
		writeJSONField(&builder, "window_after", *r.WindowAfter, false)
	}
	if r.SettingsCount != nil {
		writeJSONField(&builder, "settings_count", *r.SettingsCount, false)
	}
	if r.Error != nil {
		writeJSONField(&builder, "error", jsonError{Kind: r.Error.Kind, Offset: r.Error.Offset}, false)
	}
	builder.WriteByte('}')
	return []byte(builder.String()), nil
}

func writeJSONField(builder *strings.Builder, name string, value any, first bool) {
	if !first {
		builder.WriteByte(',')
	}
	nameJSON, err := json.Marshal(name)
	if err != nil {
		panic(err)
	}
	builder.Write(nameJSON)
	builder.WriteByte(':')
	valueJSON, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	builder.Write(valueJSON)
}
