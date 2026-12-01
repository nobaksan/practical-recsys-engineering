// api/crates/server/src/chat.rs (설계 계약 발췌)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ConditionsPatch {
    pub region_code: Option<String>,       // 법정동 시도 코드 (예: 부산 "26")
    pub lat: Option<f64>,
    pub lng: Option<f64>,
    pub at: Option<DateTime<FixedOffset>>, // 여행 기준 날짜·시각 (기본 10:00+09:00)
    pub budget: Option<Budget>,            // H2 | H4 | DAY
    pub preset: Option<Preset>,            // WITH_KIDS | RAINY_DAY | WALK | FREE | VALUE
    pub indoor_only: Option<bool>,
    pub kinds: Option<Vec<u8>>,            // 12, 14, 15, 28, 39
    pub ask_date_for_region: Option<String>,
}

#[async_trait::async_trait]
pub trait ConditionsInterpreter: Send + Sync {
    async fn interpret(&self, current: &Conditions, utterance: &str) -> Result<ConditionsPatch, ChatError>;
}
