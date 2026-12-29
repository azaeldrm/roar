package roar

/*
#include "roar.h"
*/
import "C"

import "unsafe"

type cFieldLayout struct {
	offset uintptr
	size   uintptr
}

type cStructLayout struct {
	size   uintptr
	align  uintptr
	fields map[string]cFieldLayout
}

// cStructLayouts returns the C compiler / cgo layout of all ABI structs so
// layout_test.go can verify them against abi/layout-lp64.json.
func cStructLayouts() map[string]cStructLayout {
	var mi C.roar_model_info
	var pc C.roar_piece
	var cp C.roar_chunker_params
	var bl C.roar_block
	var fn C.roar_finish
	var ep C.roar_engine_params
	var rp C.roar_run_params
	var tm C.roar_timings
	var lp C.roar_live_params
	var lf C.roar_live_fed
	var lu C.roar_live_update
	var lj C.roar_live_job

	return map[string]cStructLayout{
		"roar_model_info": {
			size:  unsafe.Sizeof(mi),
			align: unsafe.Alignof(mi),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(mi.struct_size), unsafe.Sizeof(mi.struct_size)},
				"id":          {unsafe.Offsetof(mi.id), unsafe.Sizeof(mi.id)},
				"name":        {unsafe.Offsetof(mi.name), unsafe.Sizeof(mi.name)},
				"file_name":   {unsafe.Offsetof(mi.file_name), unsafe.Sizeof(mi.file_name)},
				"size":        {unsafe.Offsetof(mi.size), unsafe.Sizeof(mi.size)},
				"sha256":      {unsafe.Offsetof(mi.sha256), unsafe.Sizeof(mi.sha256)},
				"url":         {unsafe.Offsetof(mi.url), unsafe.Sizeof(mi.url)},
				"gpu":         {unsafe.Offsetof(mi.gpu), unsafe.Sizeof(mi.gpu)},
				"hints":       {unsafe.Offsetof(mi.hints), unsafe.Sizeof(mi.hints)},
				"strict":      {unsafe.Offsetof(mi.strict), unsafe.Sizeof(mi.strict)},
				"npu":         {unsafe.Offsetof(mi.npu), unsafe.Sizeof(mi.npu)},
				"npu_decoder": {unsafe.Offsetof(mi.npu_decoder), unsafe.Sizeof(mi.npu_decoder)},
				"gpu_backend": {unsafe.Offsetof(mi.gpu_backend), unsafe.Sizeof(mi.gpu_backend)},
			},
		},
		"roar_piece": {
			size:  unsafe.Sizeof(pc),
			align: unsafe.Alignof(pc),
			fields: map[string]cFieldLayout{
				"index":       {unsafe.Offsetof(pc.index), unsafe.Sizeof(pc.index)},
				"start":       {unsafe.Offsetof(pc.start), unsafe.Sizeof(pc.start)},
				"end":         {unsafe.Offsetof(pc.end), unsafe.Sizeof(pc.end)},
				"has_overlap": {unsafe.Offsetof(pc.has_overlap), unsafe.Sizeof(pc.has_overlap)},
				"reason":      {unsafe.Offsetof(pc.reason), unsafe.Sizeof(pc.reason)},
			},
		},
		"roar_chunker_params": {
			size:  unsafe.Sizeof(cp),
			align: unsafe.Alignof(cp),
			fields: map[string]cFieldLayout{
				"struct_size":         {unsafe.Offsetof(cp.struct_size), unsafe.Sizeof(cp.struct_size)},
				"rate":                {unsafe.Offsetof(cp.rate), unsafe.Sizeof(cp.rate)},
				"min_ms":              {unsafe.Offsetof(cp.min_ms), unsafe.Sizeof(cp.min_ms)},
				"max_ms":              {unsafe.Offsetof(cp.max_ms), unsafe.Sizeof(cp.max_ms)},
				"pause_ms":            {unsafe.Offsetof(cp.pause_ms), unsafe.Sizeof(cp.pause_ms)},
				"fallback_window_ms":  {unsafe.Offsetof(cp.fallback_window_ms), unsafe.Sizeof(cp.fallback_window_ms)},
				"fallback_overlap_ms": {unsafe.Offsetof(cp.fallback_overlap_ms), unsafe.Sizeof(cp.fallback_overlap_ms)},
				"voice_rms":           {unsafe.Offsetof(cp.voice_rms), unsafe.Sizeof(cp.voice_rms)},
			},
		},
		"roar_block": {
			size:  unsafe.Sizeof(bl),
			align: unsafe.Alignof(bl),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(bl.struct_size), unsafe.Sizeof(bl.struct_size)},
				"rms":         {unsafe.Offsetof(bl.rms), unsafe.Sizeof(bl.rms)},
				"level":       {unsafe.Offsetof(bl.level), unsafe.Sizeof(bl.level)},
				"muted":       {unsafe.Offsetof(bl.muted), unsafe.Sizeof(bl.muted)},
				"has_piece":   {unsafe.Offsetof(bl.has_piece), unsafe.Sizeof(bl.has_piece)},
				"piece":       {unsafe.Offsetof(bl.piece), unsafe.Sizeof(bl.piece)},
			},
		},
		"roar_finish": {
			size:  unsafe.Sizeof(fn),
			align: unsafe.Alignof(fn),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(fn.struct_size), unsafe.Sizeof(fn.struct_size)},
				"kind":        {unsafe.Offsetof(fn.kind), unsafe.Sizeof(fn.kind)},
				"start":       {unsafe.Offsetof(fn.start), unsafe.Sizeof(fn.start)},
				"end":         {unsafe.Offsetof(fn.end), unsafe.Sizeof(fn.end)},
				"has_tail":    {unsafe.Offsetof(fn.has_tail), unsafe.Sizeof(fn.has_tail)},
				"tail":        {unsafe.Offsetof(fn.tail), unsafe.Sizeof(fn.tail)},
				"audio_ms":    {unsafe.Offsetof(fn.audio_ms), unsafe.Sizeof(fn.audio_ms)},
			},
		},
		"roar_engine_params": {
			size:  unsafe.Sizeof(ep),
			align: unsafe.Alignof(ep),
			fields: map[string]cFieldLayout{
				"struct_size":        {unsafe.Offsetof(ep.struct_size), unsafe.Sizeof(ep.struct_size)},
				"model_path":         {unsafe.Offsetof(ep.model_path), unsafe.Sizeof(ep.model_path)},
				"backend":            {unsafe.Offsetof(ep.backend), unsafe.Sizeof(ep.backend)},
				"threads":            {unsafe.Offsetof(ep.threads), unsafe.Sizeof(ep.threads)},
				"decoder_backend":    {unsafe.Offsetof(ep.decoder_backend), unsafe.Sizeof(ep.decoder_backend)},
				"dsp_lib_dir":        {unsafe.Offsetof(ep.dsp_lib_dir), unsafe.Sizeof(ep.dsp_lib_dir)},
				"pipeline_cache_dir": {unsafe.Offsetof(ep.pipeline_cache_dir), unsafe.Sizeof(ep.pipeline_cache_dir)},
				"low_priority":       {unsafe.Offsetof(ep.low_priority), unsafe.Sizeof(ep.low_priority)},
			},
		},
		"roar_run_params": {
			size:  unsafe.Sizeof(rp),
			align: unsafe.Alignof(rp),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(rp.struct_size), unsafe.Sizeof(rp.struct_size)},
				"hints":       {unsafe.Offsetof(rp.hints), unsafe.Sizeof(rp.hints)},
				"language":    {unsafe.Offsetof(rp.language), unsafe.Sizeof(rp.language)},
				"canceller":   {unsafe.Offsetof(rp.canceller), unsafe.Sizeof(rp.canceller)},
				"job":         {unsafe.Offsetof(rp.job), unsafe.Sizeof(rp.job)},
			},
		},
		"roar_timings": {
			size:  unsafe.Sizeof(tm),
			align: unsafe.Alignof(tm),
			fields: map[string]cFieldLayout{
				"mel_ms":    {unsafe.Offsetof(tm.mel_ms), unsafe.Sizeof(tm.mel_ms)},
				"encode_ms": {unsafe.Offsetof(tm.encode_ms), unsafe.Sizeof(tm.encode_ms)},
				"decode_ms": {unsafe.Offsetof(tm.decode_ms), unsafe.Sizeof(tm.decode_ms)},
				"total_ms":  {unsafe.Offsetof(tm.total_ms), unsafe.Sizeof(tm.total_ms)},
			},
		},
		"roar_live_params": {
			size:  unsafe.Sizeof(lp),
			align: unsafe.Alignof(lp),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(lp.struct_size), unsafe.Sizeof(lp.struct_size)},
				"first_ms":    {unsafe.Offsetof(lp.first_ms), unsafe.Sizeof(lp.first_ms)},
				"interval_ms": {unsafe.Offsetof(lp.interval_ms), unsafe.Sizeof(lp.interval_ms)},
				"min_ms":      {unsafe.Offsetof(lp.min_ms), unsafe.Sizeof(lp.min_ms)},
				"max_ms":      {unsafe.Offsetof(lp.max_ms), unsafe.Sizeof(lp.max_ms)},
				"pause_ms":    {unsafe.Offsetof(lp.pause_ms), unsafe.Sizeof(lp.pause_ms)},
				"strict":      {unsafe.Offsetof(lp.strict), unsafe.Sizeof(lp.strict)},
				"hints":       {unsafe.Offsetof(lp.hints), unsafe.Sizeof(lp.hints)},
				"language":    {unsafe.Offsetof(lp.language), unsafe.Sizeof(lp.language)},
			},
		},
		"roar_live_fed": {
			size:  unsafe.Sizeof(lf),
			align: unsafe.Alignof(lf),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(lf.struct_size), unsafe.Sizeof(lf.struct_size)},
				"level":       {unsafe.Offsetof(lf.level), unsafe.Sizeof(lf.level)},
				"muted":       {unsafe.Offsetof(lf.muted), unsafe.Sizeof(lf.muted)},
				"ready":       {unsafe.Offsetof(lf.ready), unsafe.Sizeof(lf.ready)},
			},
		},
		"roar_live_update": {
			size:  unsafe.Sizeof(lu),
			align: unsafe.Alignof(lu),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(lu.struct_size), unsafe.Sizeof(lu.struct_size)},
				"committed":   {unsafe.Offsetof(lu.committed), unsafe.Sizeof(lu.committed)},
				"partial":     {unsafe.Offsetof(lu.partial), unsafe.Sizeof(lu.partial)},
				"language":    {unsafe.Offsetof(lu.language), unsafe.Sizeof(lu.language)},
				"changed":     {unsafe.Offsetof(lu.changed), unsafe.Sizeof(lu.changed)},
				"ran":         {unsafe.Offsetof(lu.ran), unsafe.Sizeof(lu.ran)},
				"done":        {unsafe.Offsetof(lu.done), unsafe.Sizeof(lu.done)},
			},
		},
		"roar_live_job": {
			size:  unsafe.Sizeof(lj),
			align: unsafe.Alignof(lj),
			fields: map[string]cFieldLayout{
				"struct_size":  {unsafe.Offsetof(lj.struct_size), unsafe.Sizeof(lj.struct_size)},
				"final_phrase": {unsafe.Offsetof(lj.final_phrase), unsafe.Sizeof(lj.final_phrase)},
				"start":        {unsafe.Offsetof(lj.start), unsafe.Sizeof(lj.start)},
				"end":          {unsafe.Offsetof(lj.end), unsafe.Sizeof(lj.end)},
				"samples":      {unsafe.Offsetof(lj.samples), unsafe.Sizeof(lj.samples)},
				"hints":        {unsafe.Offsetof(lj.hints), unsafe.Sizeof(lj.hints)},
				"language":     {unsafe.Offsetof(lj.language), unsafe.Sizeof(lj.language)},
			},
		},
	}
}
