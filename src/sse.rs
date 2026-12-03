use crate::{Error, Result};

/// incremental framing keeps bytes intact until a complete event is available.
#[derive(Default)]
pub struct SseFramer {
    buffer: Vec<u8>,
}
impl SseFramer {
    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<String>> {
        self.buffer.extend_from_slice(bytes);
        let mut events = Vec::new();
        let mut cursor = 0;
        let result = (|| -> Result<Vec<String>> {
            // single forward pass over the buffer; drain all consumed frames once at the end.
            while let Some((rel_end, width)) = find_boundary(&self.buffer[cursor..]) {
                let end = cursor + rel_end;
                let text = std::str::from_utf8(&self.buffer[cursor..end])
                    .map_err(|e| Error::Protocol(e.to_string()))?;
                let mut payload: Option<String> = None;
                for line in text.split('\n').map(|s| s.trim_end_matches('\r')) {
                    if line.is_empty() || line.starts_with(':') {
                        continue;
                    }
                    if let Some(value) = line.strip_prefix("data:") {
                        let value = value.strip_prefix(' ').unwrap_or(value);
                        match &mut payload {
                            None => payload = Some(value.to_owned()),
                            Some(buf) => {
                                buf.push('\n');
                                buf.push_str(value);
                            }
                        }
                    } else {
                        return Err(Error::Protocol(format!(
                            "unsupported chat SSE line: {line}"
                        )));
                    }
                }
                if let Some(event) = payload {
                    events.push(event);
                }
                cursor = end + width;
            }
            Ok(events)
        })();
        if cursor == self.buffer.len() {
            self.buffer.clear();
        } else if cursor > 0 {
            self.buffer.drain(..cursor);
        }
        result
    }
    pub fn finish(&self) -> Result<()> {
        let tail = std::str::from_utf8(&self.buffer).map_err(|e| Error::Protocol(e.to_string()))?;
        if !tail.trim().is_empty() {
            return Err(Error::Protocol("upstream ended mid-event".into()));
        }
        Ok(())
    }
}

/// earliest `\n\n` or `\r\n\r\n` delimiter in `bytes`, as `(offset, width)`.
fn find_boundary(bytes: &[u8]) -> Option<(usize, usize)> {
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        match bytes[i] {
            b'\n' if i + 1 < len && bytes[i + 1] == b'\n' => return Some((i, 2)),
            b'\r'
                if i + 3 < len
                    && bytes[i + 1] == b'\n'
                    && bytes[i + 2] == b'\r'
                    && bytes[i + 3] == b'\n' =>
            {
                return Some((i, 4));
            }
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_lf_crlf_and_mixed_delimiters() {
        let mut framer = SseFramer::default();
        assert_eq!(
            framer.feed(b"data: one\n\ndata: two\n\n").unwrap(),
            vec!["one", "two"]
        );
        assert_eq!(
            framer
                .feed(b"data: three\r\n\r\ndata: four\r\n\r\n")
                .unwrap(),
            vec!["three", "four"]
        );
        assert_eq!(
            framer
                .feed(b"data: lf\n\ndata: crlf\r\n\r\ndata: lf2\n\n")
                .unwrap(),
            vec!["lf", "crlf", "lf2"]
        );
        assert!(framer.finish().is_ok());
    }

    #[test]
    fn reassembles_split_crlf_delimiter_across_feeds() {
        let mut framer = SseFramer::default();
        assert!(framer.feed(b"data: hello\r\n\r").unwrap().is_empty());
        assert_eq!(
            framer.feed(b"\ndata: world\r\n\r\n").unwrap(),
            vec!["hello", "world"]
        );
        assert!(framer.finish().is_ok());

        let mut framer = SseFramer::default();
        assert!(framer.feed(b"data: split\r").unwrap().is_empty());
        assert!(framer.feed(b"\n").unwrap().is_empty());
        assert!(framer.feed(b"\r").unwrap().is_empty());
        assert_eq!(framer.feed(b"\n").unwrap(), vec!["split"]);
        assert!(framer.finish().is_ok());
    }

    #[test]
    fn joins_multiline_data_and_ignores_comments() {
        let mut framer = SseFramer::default();
        let input = b": keepalive\n\n: comment\ndata: line1\ndata:line2\ndata:  spaced\n\n";
        assert_eq!(framer.feed(input).unwrap(), vec!["line1\nline2\n spaced"]);
        assert!(framer.finish().is_ok());
    }

    #[test]
    fn rejects_unknown_sse_field_and_drains_prior_frames() {
        let mut framer = SseFramer::default();
        let err = framer
            .feed(b"data: ok\n\nevent: ping\ndata: x\n\ndata: after\n\n")
            .unwrap_err();
        assert!(matches!(err, Error::Protocol(_)), "{err}");
        // the prior valid frame was drained, leaving the offending frame at the front.
        assert!(framer.buffer.starts_with(b"event: ping"));
    }

    #[test]
    fn handles_multi_frame_buffer_and_trailing_partial_frame() {
        let mut framer = SseFramer::default();
        let mut buf = Vec::new();
        for i in 0..50 {
            buf.extend_from_slice(format!("data: frame-{i}\n\n").as_bytes());
        }
        buf.extend_from_slice(b"data: partial");
        let frames = framer.feed(&buf).unwrap();
        assert_eq!(frames.len(), 50);
        assert_eq!(frames[0], "frame-0");
        assert_eq!(frames[49], "frame-49");
        assert!(framer.finish().is_err());

        assert_eq!(framer.feed(b"-tail\n\n").unwrap(), vec!["partial-tail"]);
        assert!(framer.finish().is_ok());
    }
}
