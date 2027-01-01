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

// cStructLayouts returns the C compiler / cgo layout of all 13 ABI-1 structs so
// layout_test.go can verify them against testdata/layout-lp64.json.
func cStructLayouts() map[string]cStructLayout {
	var he C.roar_hardware_event
	var mi C.roar_model_info
	var op C.roar_options
	var tp C.roar_transcribe_params
	var rs C.roar_result
	var pc C.roar_piece
	var cp C.roar_chunker_params
	var bl C.roar_block
	var fn C.roar_finish
	var lp C.roar_live_params
	var lf C.roar_live_fed
	var lu C.roar_live_update
	var lj C.roar_live_job

	return map[string]cStructLayout{
		"roar_hardware_event": {
			size:  unsafe.Sizeof(he),
			align: unsafe.Alignof(he),
			fields: map[string]cFieldLayout{
				"struct_size": {unsafe.Offsetof(he.struct_size), unsafe.Sizeof(he.struct_size)},
				"type":        {unsafe.Offsetof(he._type), unsafe.Sizeof(he._type)},
				"route":       {unsafe.Offsetof(he.route), unsafe.Sizeof(he.route)},
				"reason":      {unsafe.Offsetof(he.reason), unsafe.Sizeof(he.reason)},
				"job":         {unsafe.Offsetof(he.job), unsafe.Sizeof(he.job)},
				"waited_ms":   {unsafe.Offsetof(he.waited_ms), unsafe.Sizeof(he.waited_ms)},
			},
		},
		"roar_model_info": {
			size:  unsafe.Sizeof(mi),
			align: unsafe.Alignof(mi),
			fields: map[string]cFieldLayout{
				"struct_size":  {unsafe.Offsetof(mi.struct_size), unsafe.Sizeof(mi.struct_size)},
				"id":           {unsafe.Offsetof(mi.id), unsafe.Sizeof(mi.id)},
				"name":         {unsafe.Offsetof(mi.name), unsafe.Sizeof(mi.name)},
				"family":       {unsafe.Offsetof(mi.family), unsafe.Sizeof(mi.family)},
				"license":      {unsafe.Offsetof(mi.license), unsafe.Sizeof(mi.license)},
				"memory_bytes": {unsafe.Offsetof(mi.memory_bytes), unsafe.Sizeof(mi.memory_bytes)},
				"file_name":    {unsafe.Offsetof(mi.file_name), unsafe.Sizeof(mi.file_name)},
				"size":         {unsafe.Offsetof(mi.size), unsafe.Sizeof(mi.size)},
				"sha256":       {unsafe.Offsetof(mi.sha256), unsafe.Sizeof(mi.sha256)},
				"url":          {unsafe.Offsetof(mi.url), unsafe.Sizeof(mi.url)},
				"gpu":          {unsafe.Offsetof(mi.gpu), unsafe.Sizeof(mi.gpu)},
				"hints":        {unsafe.Offsetof(mi.hints), unsafe.Sizeof(mi.hints)},
				"strict":       {unsafe.Offsetof(mi.strict), unsafe.Sizeof(mi.strict)},
				"npu":          {unsafe.Offsetof(mi.npu), unsafe.Sizeof(mi.npu)},
			},
		},
		"roar_options": {
			size:  unsafe.Sizeof(op),
			align: unsafe.Alignof(op),
			fields: map[string]cFieldLayout{
				"struct_size":        {unsafe.Offsetof(op.struct_size), unsafe.Sizeof(op.struct_size)},
				"model_path":         {unsafe.Offsetof(op.model_path), unsafe.Sizeof(op.model_path)},
				"route":              {unsafe.Offsetof(op.route), unsafe.Sizeof(op.route)},
				"threads":            {unsafe.Offsetof(op.threads), unsafe.Sizeof(op.threads)},
				"low_priority":       {unsafe.Offsetof(op.low_priority), unsafe.Sizeof(op.low_priority)},
				"npu_wait_ms":        {unsafe.Offsetof(op.npu_wait_ms), unsafe.Sizeof(op.npu_wait_ms)},
				"dsp_lib_dir":        {unsafe.Offsetof(op.dsp_lib_dir), unsafe.Sizeof(op.dsp_lib_dir)},
				"pipeline_cache_dir": {unsafe.Offsetof(op.pipeline_cache_dir), unsafe.Sizeof(op.pipeline_cache_dir)},
				"strict":             {unsafe.Offsetof(op.strict), unsafe.Sizeof(op.strict)},
				"disable_vulkan":     {unsafe.Offsetof(op.disable_vulkan), unsafe.Sizeof(op.disable_vulkan)},
				"skip_routes":        {unsafe.Offsetof(op.skip_routes), unsafe.Sizeof(op.skip_routes)},
			},
		},
		"roar_transcribe_params": {
			size:  unsafe.Sizeof(tp),
			align: unsafe.Alignof(tp),
			fields: map[string]cFieldLayout{
				"struct_size":   {unsafe.Offsetof(tp.struct_size), unsafe.Sizeof(tp.struct_size)},
				"samples":       {unsafe.Offsetof(tp.samples), unsafe.Sizeof(tp.samples)},
				"sample_count":  {unsafe.Offsetof(tp.sample_count), unsafe.Sizeof(tp.sample_count)},
				"job":           {unsafe.Offsetof(tp.job), unsafe.Sizeof(tp.job)},
				"listener":      {unsafe.Offsetof(tp.listener), unsafe.Sizeof(tp.listener)},
				"listener_user": {unsafe.Offsetof(tp.listener_user), unsafe.Sizeof(tp.listener_user)},
				"hints":         {unsafe.Offsetof(tp.hints), unsafe.Sizeof(tp.hints)},
				"language":      {unsafe.Offsetof(tp.language), unsafe.Sizeof(tp.language)},
				"strict":        {unsafe.Offsetof(tp.strict), unsafe.Sizeof(tp.strict)},
			},
		},
		"roar_result": {
			size:  unsafe.Sizeof(rs),
			align: unsafe.Alignof(rs),
			fields: map[string]cFieldLayout{
				"struct_size":      {unsafe.Offsetof(rs.struct_size), unsafe.Sizeof(rs.struct_size)},
				"job":              {unsafe.Offsetof(rs.job), unsafe.Sizeof(rs.job)},
				"route":            {unsafe.Offsetof(rs.route), unsafe.Sizeof(rs.route)},
				"fell_back":        {unsafe.Offsetof(rs.fell_back), unsafe.Sizeof(rs.fell_back)},
				"fallback_reason":  {unsafe.Offsetof(rs.fallback_reason), unsafe.Sizeof(rs.fallback_reason)},
				"hardware_wait_ms": {unsafe.Offsetof(rs.hardware_wait_ms), unsafe.Sizeof(rs.hardware_wait_ms)},
				"first_output_ms":  {unsafe.Offsetof(rs.first_output_ms), unsafe.Sizeof(rs.first_output_ms)},
				"total_ms":         {unsafe.Offsetof(rs.total_ms), unsafe.Sizeof(rs.total_ms)},
				"stopped":          {unsafe.Offsetof(rs.stopped), unsafe.Sizeof(rs.stopped)},
				"text":             {unsafe.Offsetof(rs.text), unsafe.Sizeof(rs.text)},
				"language":         {unsafe.Offsetof(rs.language), unsafe.Sizeof(rs.language)},
				"route_detail":     {unsafe.Offsetof(rs.route_detail), unsafe.Sizeof(rs.route_detail)},
				"audio_ms":         {unsafe.Offsetof(rs.audio_ms), unsafe.Sizeof(rs.audio_ms)},
				"mel_ms":           {unsafe.Offsetof(rs.mel_ms), unsafe.Sizeof(rs.mel_ms)},
				"encode_ms":        {unsafe.Offsetof(rs.encode_ms), unsafe.Sizeof(rs.encode_ms)},
				"decode_ms":        {unsafe.Offsetof(rs.decode_ms), unsafe.Sizeof(rs.decode_ms)},
				"swap_ms":          {unsafe.Offsetof(rs.swap_ms), unsafe.Sizeof(rs.swap_ms)},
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
