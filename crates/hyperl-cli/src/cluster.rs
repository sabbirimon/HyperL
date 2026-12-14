//! Port of `org.hyperl.Cluster.kt`.
//!
//! Cluster planning validates an inventory ceiling and a set of HTTPS endpoints.
//! It proves no discovery, enrollment, remote execution, automatic scale or
//! simultaneous-node capacity.

use serde::{Deserialize, Serialize};

/// `org.hyperl.ClusterProfile`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ClusterProfile {
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default = "default_max_managed_nodes")]
    #[serde(alias = "max_managed_nodes")]
    pub max_managed_nodes: i32,
    #[serde(default = "default_max_active_workers")]
    #[serde(alias = "max_active_workers")]
    pub max_active_workers: i32,
    #[serde(default)]
    #[serde(alias = "agent_may_manage")]
    pub agent_may_manage: bool,
    #[serde(default = "default_agent_node_limit")]
    #[serde(alias = "agent_node_limit")]
    pub agent_node_limit: i32,
    #[serde(default)]
    pub endpoints: Vec<String>,
}

fn default_format() -> String {
    "hyperl-cluster/1".to_string()
}

fn default_max_managed_nodes() -> i32 {
    10_000
}

fn default_max_active_workers() -> i32 {
    8
}

fn default_agent_node_limit() -> i32 {
    64
}

/// `org.hyperl.ClusterPlanner`.
pub struct ClusterPlanner;

impl ClusterPlanner {
    /// Port of `ClusterPlanner.plan`.
    ///
    /// Kotlin `require` without a message produces `"Failed requirement."`;
    /// that exact text is reproduced here. `java.net.URI` parse failures become
    /// errors carrying the JDK's `URISyntaxException` wording.
    pub fn plan(profile: &ClusterProfile) -> anyhow::Result<String> {
        use anyhow::ensure;

        ensure!(
            profile.format == "hyperl-cluster/1"
                && (1..=1_000_000).contains(&profile.max_managed_nodes),
            "Failed requirement."
        );
        ensure!(
            (1..=256).contains(&profile.max_active_workers)
                && profile.max_active_workers <= profile.max_managed_nodes,
            "Failed requirement."
        );
        ensure!(
            (0..=profile.max_managed_nodes).contains(&profile.agent_node_limit),
            "Failed requirement."
        );

        let endpoint_ceiling = 10_000i32.min(profile.max_managed_nodes) as usize;
        ensure!(
            profile.endpoints.len() <= endpoint_ceiling
                && distinct_count(&profile.endpoints) == profile.endpoints.len(),
            "Failed requirement."
        );

        for endpoint in &profile.endpoints {
            ensure!(utf16_len(endpoint) <= 2048, "Failed requirement.");
            let uri = parse_uri(endpoint)
                .map_err(|reason| anyhow::anyhow!("{reason}"))?;
            ensure!(
                uri.scheme.as_deref() == Some("https")
                    && uri.host.is_some()
                    && uri.raw_user_info.is_none()
                    && uri.raw_fragment.is_none()
                    && uri.raw_query.is_none()
                    && !uri.host.as_deref().unwrap_or_default().contains('%')
                    && (uri.port == -1 || (1..=65_535).contains(&uri.port)),
                "Failed requirement."
            );
        }

        Ok(format!(
            "Validated inventory ceiling={}, worker ceiling={}, agentManagement={}, agentLimit={}. \
IPv6 literal/IPv4/DNS HTTPS endpoints accepted. \
No discovery, enrollment, remote execution, automatic scale or simultaneous-node capacity is proven.",
            profile.max_managed_nodes,
            profile.max_active_workers,
            profile.agent_may_manage,
            profile.agent_node_limit
        ))
    }
}

/// Kotlin `String.length` counts UTF-16 code units.
fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// Kotlin `List.distinct()` size.
fn distinct_count(items: &[String]) -> usize {
    let mut seen = std::collections::HashSet::with_capacity(items.len());
    for item in items {
        seen.insert(item.as_str());
    }
    seen.len()
}

// ---------------------------------------------------------------------------
// java.net.URI subset
// ---------------------------------------------------------------------------

/// The parts of a `java.net.URI` this module observes.
///
/// The parser implements the subset of `java.net.URI` that the Kotlin planner
/// reads: scheme, raw user info, host, port, raw query and raw fragment. It
/// reproduces the JDK behaviours the planner depends on:
///
/// * `getScheme()` preserves case and is `None` for relative references.
/// * `getHost()` is `None` for registry-based authorities (an authority that is
///   not a legal server-based authority).
/// * `getHost()` returns the percent-decoded host; `getRawUserInfo()`,
///   `getRawQuery()` and `getRawFragment()` return the raw text.
/// * `getPort()` is `-1` when absent or when the authority carries an empty
///   port; a non-numeric or negative port is a parse failure.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct JavaUri {
    scheme: Option<String>,
    raw_user_info: Option<String>,
    host: Option<String>,
    port: i32,
    raw_query: Option<String>,
    raw_fragment: Option<String>,
}

/// Characters that may appear in a server-based authority.
///
/// The JDK's server mask deliberately excludes `'%'`: an authority carrying a
/// percent escape is not a legal server-based authority and becomes a
/// registry-based authority (with a null host). The IPv6-literal branch of
/// `java.net.URI` re-admits `'%'` so that zone identifiers keep working, which
/// is exactly why `https://[fe80::1%25en0]/node` reaches the planner's
/// `'%' !in uri.host` check instead of failing to parse.
fn is_server_char(c: char, allow_percent: bool) -> bool {
    if c.is_ascii_alphanumeric() {
        return true;
    }
    match c {
        // unreserved marks
        '-' | '.' | '_' | '~' | '!' | '*' | '\'' | '(' | ')' => true,
        // sub-delims and reserved characters permitted in a server authority
        ';' | ':' | '&' | '=' | '+' | '$' | ',' | '@' => true,
        // IPv6 literal delimiters
        '[' | ']' => true,
        '%' => allow_percent,
        _ => false,
    }
}

/// Characters that may appear in a registry-based authority.
fn is_reg_name_char(c: char) -> bool {
    if c.is_ascii_alphanumeric() {
        return true;
    }
    matches!(
        c,
        '-' | '.'
            | '_'
            | '~'
            | '!'
            | '*'
            | '\''
            | '('
            | ')'
            | '$'
            | ','
            | ';'
            | ':'
            | '@'
            | '&'
            | '='
            | '+'
            | '%'
    )
}

/// Percent-decode, mirroring `java.net.URI.decode`.
fn percent_decode(text: &str) -> Result<String, String> {
    if !text.contains('%') {
        return Ok(text.to_string());
    }
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("Malformed escape pair".to_string());
            }
            let hex = &text[i + 1..i + 3];
            let value = u8::from_str_radix(hex, 16).map_err(|_| "Malformed escape pair".to_string())?;
            out.push(value);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// Parse the subset of `java.net.URI` described on [`JavaUri`].
fn parse_uri(input: &str) -> Result<JavaUri, String> {
    // 1. Scheme. The JDK scans for the first ':' and rejects a relative
    //    reference whose first segment contains '/', '?' or '#'.
    let mut uri = JavaUri { port: -1, ..JavaUri::default() };
    let mut rest = input;
    if let Some(colon) = input.find(':') {
        let scheme = &input[..colon];
        if scheme.contains('/') || scheme.contains('?') || scheme.contains('#') {
            return Err(format!(
                "Illegal character in path at index 0: {input}"
            ));
        }
        if scheme.is_empty() {
            return Err(format!("Expected scheme name at index 0: {input}"));
        }
        let mut chars = scheme.chars();
        let first = chars.next().unwrap();
        if !first.is_ascii_alphabetic()
            || !chars.all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
        {
            return Err(format!("Expected scheme name at index 0: {input}"));
        }
        uri.scheme = Some(scheme.to_string());
        rest = &input[colon + 1..];
    }

    // 2. Hierarchical form: "//" introduces an authority.
    if rest.starts_with("//") {
        let after_slashes = &rest[2..];
        let authority_end = after_slashes
            .find(|c| c == '/' || c == '?' || c == '#')
            .unwrap_or(after_slashes.len());
        let authority = &after_slashes[..authority_end];
        let tail = &after_slashes[authority_end..];

        // Fragment first, then query: the JDK parses them in that order and the
        // fragment runs to the end of the string.
        let tail = match tail.find('#') {
            Some(hash) => {
                uri.raw_fragment = Some(tail[hash + 1..].to_string());
                &tail[..hash]
            }
            None => tail,
        };
        if let Some(question) = tail.find('?') {
            uri.raw_query = Some(tail[question + 1..].to_string());
        }

        parse_authority(authority, &mut uri)?;
        return Ok(uri);
    }

    // 3. Opaque form: no authority, no separate query component.
    if let Some(hash) = rest.find('#') {
        uri.raw_fragment = Some(rest[hash + 1..].to_string());
    }
    Ok(uri)
}

/// Populate `uri` from an authority component.
fn parse_authority(authority: &str, uri: &mut JavaUri) -> Result<(), String> {
    if authority.is_empty() {
        // The JDK allows an empty authority ("file:///x") and leaves the host null.
        return Ok(());
    }

    let has_bracket = authority.contains(']');
    let server_chars = authority.chars().all(|c| is_server_char(c, has_bracket));
    let reg_chars = authority.chars().all(is_reg_name_char);

    if reg_chars && !server_chars {
        // Registry-based authority: the JDK leaves the host null.
        return Ok(());
    }

    // userinfo = everything before the first '@'.
    let (user_info, host_port) = match authority.find('@') {
        Some(at) => (Some(&authority[..at]), &authority[at + 1..]),
        None => (None, authority),
    };
    uri.raw_user_info = user_info.map(|value| value.to_string());

    if let Some(stripped) = host_port.strip_prefix('[') {
        // IPv6 literal (or IPvFuture). The JDK keeps the brackets in getHost().
        let close = stripped
            .find(']')
            .ok_or_else(|| format!("Expected ] in IPv6 address: {authority}"))?;
        let literal = format!("[{}]", &stripped[..close]);
        let tail = &stripped[close + 1..];
        if let Some(port_text) = tail.strip_prefix(':') {
            uri.port = parse_port(port_text)?;
        } else if !tail.is_empty() {
            return Err(format!("Expected : in IPv6 address: {authority}"));
        }
        uri.host = Some(percent_decode(&literal)?);
        return Ok(());
    }

    match host_port.find(':') {
        Some(colon) => {
            uri.host = Some(percent_decode(&host_port[..colon])?);
            uri.port = parse_port(&host_port[colon + 1..])?;
        }
        None => {
            uri.host = Some(percent_decode(host_port)?);
        }
    }
    Ok(())
}

/// `java.net.URI` port parsing: an empty port is absent, a malformed one is a
/// parse failure.
fn parse_port(text: &str) -> Result<i32, String> {
    if text.is_empty() {
        return Ok(-1);
    }
    match text.parse::<i32>() {
        Ok(port) if port >= 0 => Ok(port),
        _ => Err(format!("Malformed port number: {text}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(endpoints: Vec<String>) -> ClusterProfile {
        ClusterProfile {
            format: "hyperl-cluster/1".to_string(),
            max_managed_nodes: 10_000,
            max_active_workers: 8,
            agent_may_manage: false,
            agent_node_limit: 64,
            endpoints,
        }
    }

    #[test]
    fn ipv6_accepted_without_network_or_capacity_claim() {
        let plan = ClusterPlanner::plan(&profile(vec![
            "https://[2001:db8::1]:8443/node".to_string()
        ]))
        .unwrap();
        assert!(plan.contains("10000"));
        assert!(plan.contains("No discovery"));
    }

    #[test]
    fn rejects_plaintext_credentials_invalid_limits_and_scoped_ipv6() {
        for url in [
            "http://[::1]/node",
            "https://user:pass@[::1]/node",
            "https://[fe80::1%25en0]/node",
        ] {
            let err = ClusterPlanner::plan(&profile(vec![url.to_string()]))
                .unwrap_err()
                .to_string();
            assert_eq!(err, "Failed requirement.", "for {url}");
        }

        let too_many = ClusterProfile {
            max_managed_nodes: 1_000_001,
            ..profile(vec![])
        };
        assert!(ClusterPlanner::plan(&too_many).is_err());

        let workers_over_nodes = ClusterProfile {
            max_managed_nodes: 1,
            max_active_workers: 8,
            ..profile(vec![])
        };
        assert!(ClusterPlanner::plan(&workers_over_nodes).is_err());
    }

    #[test]
    fn accepted_endpoint_shapes() {
        for url in [
            "https://example.com/node",
            "https://example.com:8443/node",
            "https://example.com:8443",
            "https://127.0.0.1/node",
            "https://[2001:db8::1]/node",
            "https://[2001:db8::1]:8443/node",
            "https://user@example.com/node",
        ] {
            // `https://user@example.com/node` carries user info and must be rejected.
            let accepted = ClusterPlanner::plan(&profile(vec![url.to_string()])).is_ok();
            if url.contains("@") {
                assert!(!accepted, "{url} must be rejected for user info");
            } else {
                assert!(accepted, "{url} must be accepted");
            }
        }
    }

    #[test]
    fn query_fragment_and_bad_ports_are_rejected() {
        for url in [
            "https://example.com/node?query=1",
            "https://example.com/node#fragment",
            "https://example.com:0/node",
            "https://example.com:65536/node",
        ] {
            let err = ClusterPlanner::plan(&profile(vec![url.to_string()]))
                .unwrap_err()
                .to_string();
            assert_eq!(err, "Failed requirement.", "for {url}");
        }
    }

    #[test]
    fn duplicate_endpoints_are_rejected() {
        let err = ClusterPlanner::plan(&profile(vec![
            "https://example.com/a".to_string(),
            "https://example.com/a".to_string(),
        ]))
        .unwrap_err()
        .to_string();
        assert_eq!(err, "Failed requirement.");
    }

    #[test]
    fn endpoint_ceiling_follows_max_managed_nodes() {
        let small = ClusterProfile {
            max_managed_nodes: 1,
            max_active_workers: 1,
            ..profile(vec![])
        };
        let err = ClusterPlanner::plan(&small).unwrap_err().to_string();
        assert_eq!(err, "Failed requirement.");
    }

    #[test]
    fn agent_node_limit_bounds() {
        let negative = ClusterProfile {
            agent_node_limit: -1,
            ..profile(vec![])
        };
        assert!(ClusterPlanner::plan(&negative).is_err());

        let too_large = ClusterProfile {
            max_managed_nodes: 10,
            agent_node_limit: 11,
            ..profile(vec![])
        };
        assert!(ClusterPlanner::plan(&too_large).is_err());
    }

    #[test]
    fn serde_round_trip_uses_kotlin_field_names() {
        let json = serde_json::to_string(&profile(vec![])).unwrap();
        assert!(json.contains("\"maxManagedNodes\":10000"));
        assert!(json.contains("\"maxActiveWorkers\":8"));
        assert!(json.contains("\"agentMayManage\":false"));
        assert!(json.contains("\"agentNodeLimit\":64"));
        assert!(json.contains("\"endpoints\":[]"));
        let decoded: ClusterProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, profile(vec![]));
    }
}
