// api/crates/collect/src/blog.rs (강조 토큰 파서 핵심 구조)
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct TextSpan { pub text: String, pub strong: bool }

pub fn tokenize_naver_highlight(raw: &str) -> Vec<TextSpan> {
    let (mut out, mut rest) = (Vec::new(), raw);
    while let Some(s) = rest.find("<b>") {
        if s > 0 { out.push(TextSpan { text: decode_entities(&rest[..s]), strong: false }); }
        let after = &rest[s + 3..];
        match after.find("</b>") {
            Some(e) => {
                out.push(TextSpan { text: decode_entities(&after[..e]), strong: true });
                rest = &after[e + 4..];
            }
            None => { // 닫히지 않은 <b> 방어: 패닉 없이 일반 글자로 처리
                out.push(TextSpan { text: decode_entities(&rest[s..]), strong: false });
                return out;
            }
        }
    }
    if !rest.is_empty() { out.push(TextSpan { text: decode_entities(rest), strong: false }); }
    out
}
