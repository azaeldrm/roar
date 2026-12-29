package roar

import (
	"net/url"
	"strconv"
	"strings"
)

// This file holds the URL, redirect-host, and Content-Range checks for ModelStore.

func isSafeHTTPSURL(u *url.URL) bool {
	if u == nil {
		return false
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return false
	}
	if u.Hostname() == "" || u.User != nil {
		return false
	}
	port := u.Port()
	return port == "" || port == "443"
}

func isAllowedBuiltinURL(u *url.URL) bool {
	if !isSafeHTTPSURL(u) {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "huggingface.co" ||
		host == "cas-bridge.xethub.hf.co" ||
		(strings.HasSuffix(host, ".cdn.hf.co") && len(host) > len(".cdn.hf.co"))
}

func parseSafeHTTPSURL(op, raw string) (*url.URL, error) {
	if err := validateNoNUL(op, "url", raw); err != nil {
		return nil, err
	}
	u, err := url.Parse(raw)
	if err != nil || !isSafeHTTPSURL(u) {
		return nil, &Error{
			Status: StatusInvalidArg,
			Op:     op,
			Detail: "URL must use HTTPS on the default port without credentials",
		}
	}
	return u, nil
}

type parsedContentRange struct {
	start int64
	end   int64
	total int64
}

func parseContentRange(header string) (parsedContentRange, bool) {
	m := contentRangeRe.FindStringSubmatch(strings.TrimSpace(header))
	if m == nil {
		return parsedContentRange{}, false
	}
	start, err1 := strconv.ParseInt(m[1], 10, 64)
	end, err2 := strconv.ParseInt(m[2], 10, 64)
	total, err3 := strconv.ParseInt(m[3], 10, 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return parsedContentRange{}, false
	}
	if start < 0 || end < start || total != end+1 {
		return parsedContentRange{}, false
	}
	return parsedContentRange{start: start, end: end, total: total}, true
}
