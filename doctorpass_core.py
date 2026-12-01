"""
닥터패스 — 모델 모듈 (데이터 시뮬레이션 · 학습 · 예측)
------------------------------------------------------------
STAGE 1  진료과 매칭 : char n-gram TF-IDF + 로지스틱 회귀 (SBERT 교체 가능 구조)
STAGE 2  대기 병목 예측 : LightGBM 4-클래스 (여유·보통·혼잡·매우혼잡) + SHAP 근거

※ 공공데이터 원본이 아니라 공공 통계 구조를 본뜬 시뮬레이션 데이터입니다.
   데이터 생성 순서와 시드는 doctorpass_poc.py와 같아서 포스터 수치와 동일하게 재현됩니다.
"""
import re
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------
DEPTS = ["내과", "소아청소년과", "이비인후과", "가정의학과", "피부과", "정형외과",
         "외과", "안과", "치과", "산부인과", "비뇨의학과", "신경과"]
SLOTS = ["출근 전 (8~9시)", "오전 (10~12시)", "점심 직후 (13~14시)", "오후 (15~17시)",
         "퇴근 후 (18~19시)", "야간 (20시~)"]
SLOT_SHORT = ["출근전", "오전", "점심", "오후", "퇴근후", "야간"]
SLOT_EFFECT = np.array([0.9, 0.7, 0.8, -0.3, 0.9, -0.2])
WEEKDAY_EFFECT = np.array([1.0, 0.3, 0.0, 0.1, 0.2, 0.6])
SLOT_CLOSE_HOURS = np.array([10, 8, 5, 3, 1, 0.5])
LABELS = ["여유", "보통", "혼잡", "매우혼잡"]
REGIONS = ["서울권", "경기권", "인천권", "영남권", "충청·호남권"]
REGION_CODE = ["서울", "경기", "인천", "영남", "충청호남"]
# 진료과별 유행 지표 민감도 (독감, 호흡기, 장관감염, 결막염)
EPI_W = {
    "내과": (0.8, 0.6, 0.9, 0.0), "소아청소년과": (1.0, 1.0, 0.8, 0.3), "이비인후과": (0.7, 1.0, 0.0, 0.0),
    "가정의학과": (0.6, 0.5, 0.6, 0.0), "피부과": (0.0, 0.0, 0.0, 0.0), "정형외과": (0.0, 0.0, 0.0, 0.0),
    "외과": (0.0, 0.0, 0.0, 0.0), "안과": (0.0, 0.0, 0.0, 1.2), "치과": (0.0, 0.0, 0.0, 0.0),
    "산부인과": (0.0, 0.0, 0.0, 0.0), "비뇨의학과": (0.0, 0.0, 0.0, 0.0), "신경과": (0.2, 0.0, 0.0, 0.0),
}
FEATS = ["weekday", "slot", "holiday_adj", "month", "dept", "flu_growth", "resp_growth",
         "gi_growth", "conj_growth", "dept_demand", "density", "hours_to_close", "night_service"]
FEAT_KO = {"weekday": "요일", "slot": "시간대", "holiday_adj": "공휴일 전후", "month": "월",
           "dept": "진료과", "flu_growth": "독감 증가율", "resp_growth": "호흡기 증가율",
           "gi_growth": "장관감염 증가율", "conj_growth": "결막염 증가율", "dept_demand": "계절·진료과 수요",
           "density": "동일 진료과 밀도", "hours_to_close": "마감까지 시간",
           "night_service": "야간 진료 여부"}

EMERGENCY = ["흉통", "가슴이 아파", "가슴이 아프", "가슴 통증", "가슴이 조여", "숨이 안", "숨을 못", "호흡곤란", "숨쉬기 힘",
             "의식이 없", "의식을 잃", "의식이 흐", "의식 저하", "정신을 잃", "쓰러", "기절", "마비", "말이 어눌", "피를 토", "토혈", "경련", "발작",
             "벼락", "극심한 두통", "인생 최악의 두통", "피가 멈추지", "피가 안 멈", "임신 중 출혈", "임신 중인데 피",
             "갑자기 한쪽", "갑자기 안 보"]

SYM = {
    "내과": ["배가 살살 아파요", "속이 쓰려요", "설사를 계속 해요", "소화가 안 되고 더부룩해요",
            "열이 나고 몸살 기운이 있어요", "기침이 나고 열이 있어요", "토할 것 같아요", "명치가 아파요"],
    "소아청소년과": ["아이가 열이 나요", "애가 기침을 해요", "아기가 설사를 해요", "아이가 밥을 안 먹고 보채요",
                "아이 목이 부었어요", "애가 배가 아프대요", "아기 몸에 열꽃이 폈어요", "아이가 콧물을 흘려요"],
    "이비인후과": ["목이 따끔거려요", "코가 막히고 콧물이 나요", "귀가 먹먹해요", "침 삼킬 때 목이 아파요",
              "목이 부었어요", "재채기가 계속 나요", "귀에서 소리가 나요", "기침이 나고 목이 아파요"],
    "가정의학과": ["몸이 전체적으로 피곤해요", "건강검진 결과 상담받고 싶어요", "열이 나고 몸살 기운이 있어요",
              "혈압이 좀 높게 나와요", "잠을 잘 못 자요", "감기 기운이 있어요", "어지러워요", "기운이 없어요"],
    "피부과": ["피부에 두드러기가 났어요", "얼굴에 뭐가 났어요", "가려워서 긁었더니 빨개졌어요", "발진이 생겼어요",
            "여드름이 심해졌어요", "피부가 벗겨져요", "몸에 붉은 반점이 생겼어요", "무좀 같아요"],
    "정형외과": ["무릎이 시큰거려요", "허리가 아파요", "발목을 삐었어요", "어깨가 안 올라가요",
              "손목이 저려요", "목이 뻐근하고 아파요", "넘어져서 팔이 아파요", "관절이 쑤셔요"],
    "외과": ["손을 칼에 베였어요", "넘어져서 무릎이 까졌어요", "몸에 종기가 났어요", "엉덩이에 혹이 만져져요",
            "항문이 아프고 피가 나요", "발톱이 살을 파고들어요", "치질 같아요", "가슴에 멍울이 만져져요",
            "치질 때문에 앉기가 힘들어요", "항문 쪽에 뭐가 튀어나왔어요", "상처가 곪았어요"],
    "안과": ["눈이 충혈됐어요", "눈곱이 많이 껴요", "눈에 다래끼가 났어요", "눈이 침침하고 잘 안 보여요",
            "눈이 가렵고 따가워요", "눈에 뭐가 들어간 것 같아요", "눈이 뻑뻑하고 시려요", "눈꺼풀이 부었어요"],
    "치과": ["이가 너무 아파요", "잇몸이 붓고 피가 나요", "찬 거 먹으면 이가 시려요", "사랑니 쪽이 아파요",
            "충치가 있는 것 같아요", "이가 흔들려요", "씹을 때 이가 아파요", "잇몸에서 고름이 나와요",
            "어금니가 욱신욱신해요", "이가 깨졌어요", "이를 뽑아야 할 것 같아요"],
    "산부인과": ["생리통이 너무 심해요", "생리를 몇 달째 안 해요", "냉이 많아지고 냄새가 나요", "생리 양이 너무 많아요",
              "질 쪽이 가려워요", "생리 주기가 불규칙해요", "임신 테스트기에 두 줄이 나왔어요", "생리 기간이 아닌데 피가 비쳐요"],
    "비뇨의학과": ["소변 볼 때 따끔거려요", "소변을 너무 자주 봐요", "소변에 피가 섞여 나와요", "소변을 봐도 시원하지 않아요",
              "옆구리가 아프고 소변이 탁해요", "밤에 소변 때문에 자주 깨요", "소변 줄기가 약해졌어요", "고환 쪽이 아파요"],
    "신경과": ["머리가 지끈지끈 아파요", "두통이 자주 와요", "편두통이 심해요", "빙글빙글 어지러워요",
            "손발이 저리고 감각이 둔해요", "손이 떨려요", "기억력이 자꾸 깜빡깜빡해요", "얼굴 한쪽이 떨려요"],
}
PRE = ["", "어제부터 ", "며칠째 ", "아침부터 ", "일주일 정도 ", "갑자기 "]
POST = ["", " 어디로 가야 하나요", " 병원 가야 할까요", " 좀 심해요", " 계속 그래요"]

# 증상 요약 카드용 키워드
SYMPTOM_KEYWORDS = {
    "복통": ["배가", "복통", "명치"], "속쓰림": ["속이 쓰", "쓰려"], "설사": ["설사"], "구토·메스꺼움": ["토할", "구토", "메스"],
    "발열": ["열이", "열나", "발열", "열꽃"], "기침": ["기침"], "인후통": ["목이 아", "목이 따", "목이 부", "삼킬"],
    "콧물·코막힘": ["콧물", "코가 막"], "몸살": ["몸살"], "피로": ["피곤", "기운이 없"], "어지럼": ["어지"],
    "두드러기·발진": ["두드러기", "발진", "반점"], "가려움": ["가려"], "여드름": ["여드름"],
    "관절통": ["무릎", "관절", "시큰"], "요통": ["허리"], "염좌": ["삐었", "접질"], "어깨 통증": ["어깨"],
    "손목 저림": ["손목"], "귀 증상": ["귀가", "귀에서"], "수면 문제": ["잠을"],
    "상처": ["베였", "까졌", "찢어"], "종기·혹": ["종기", "혹이", "멍울"], "항문 통증·출혈": ["항문", "치질"],
    "내성 발톱": ["발톱"], "눈 충혈·분비물": ["충혈", "눈곱"], "다래끼": ["다래끼"], "시력 저하": ["침침", "안 보여"],
    "눈 이물감·건조": ["눈에 뭐가", "뻑뻑"], "치통": ["이가", "사랑니", "충치"], "잇몸 문제": ["잇몸"],
    "생리 문제": ["생리"], "질 분비물·가려움": ["냉이", "질 쪽"], "임신 관련": ["임신"],
    "배뇨 불편": ["소변"], "옆구리 통증": ["옆구리"], "두통": ["두통", "머리가", "편두통"],
    "손발 저림": ["손발", "감각이 둔"], "떨림": ["떨려"], "기억력 저하": ["기억력"],
}
ONSET = [("오늘 아침부터", "아침부터"), ("어제부터", "어제부터"), ("며칠째", "며칠째"),
         ("일주일 정도", "일주일"), ("갑자기", "갑자기")]


def season_demand(dept, month):
    winter = np.cos((month - 1) / 12 * 2 * np.pi)
    return {"내과": 0.4 * winter, "소아청소년과": 0.6 * winter, "이비인후과": 0.6 * winter,
            "가정의학과": 0.3 * winter, "피부과": -0.5 * winter, "정형외과": 0.1 * winter,
            "외과": -0.2 * winter, "안과": -0.4 * winter, "치과": 0.0, "산부인과": 0.0,
            "비뇨의학과": -0.3 * winter, "신경과": 0.15 * winter}[dept]


# ---------------------------------------------------------------------
# 학습 (PoC와 동일한 순서·시드)
# ---------------------------------------------------------------------
def build_and_train():
    rng = np.random.default_rng(42)
    n_region, weeks = 5, 52
    w = np.arange(weeks)
    flu = np.clip(np.exp(-((w - 2) % 52 - 0) ** 2 / 40) + np.exp(-((w - 52)) ** 2 / 40), 0, None)
    gi = np.exp(-((w - 30) ** 2) / 50)
    resp = 0.6 * flu + 0.3 * np.exp(-((w - 12) ** 2) / 30)
    conj = np.exp(-((w - 33) ** 2) / 40)          # 유행성 각결막염: 여름(8월) 정점

    def growth(series):
        return np.diff(np.r_[series[0], series])

    epi = {}
    for r in range(n_region):
        noise = lambda: rng.normal(0, 0.03, weeks)
        epi[r] = np.stack([growth(flu + noise()), growth(resp + noise()), growth(gi + noise()),
                           growth(conj + noise())], 1)

    n_clinic = 360
    clinics = pd.DataFrame({
        "clinic_id": np.arange(n_clinic),
        "dept": rng.choice(DEPTS, n_clinic, p=[0.17, 0.09, 0.10, 0.09, 0.06, 0.10,
                                               0.06, 0.06, 0.12, 0.05, 0.04, 0.06]),
        "region": rng.integers(0, n_region, n_clinic),
        "density": rng.poisson(3, n_clinic),
        "night_service": rng.random(n_clinic) < 0.25,
        "clinic_effect": rng.normal(0, 0.45, n_clinic),
    })

    rows = []
    holidays = set(rng.choice(np.arange(364), 15, replace=False))
    for day in range(364):
        week, wd = day // 7, day % 7
        if wd == 6:
            continue
        month = min(12, day // 30 + 1)
        hol_adj = int((day - 1) in holidays or (day + 1) in holidays)
        sample = clinics.sample(80, random_state=int(rng.integers(1e9)))
        for _, c in sample.iterrows():
            g = epi[c.region][week]
            ew = EPI_W[c.dept]
            for s in range(6):
                if s == 5 and not c.night_service:
                    continue
                rows.append(dict(
                    weekday=wd, slot=s, holiday_adj=hol_adj, month=month, dept=c.dept,
                    flu_growth=g[0], resp_growth=g[1], gi_growth=g[2], conj_growth=g[3],
                    epi_weighted=ew[0] * g[0] + ew[1] * g[1] + ew[2] * g[2] + ew[3] * g[3],
                    dept_demand=season_demand(c.dept, month),
                    density=c.density, hours_to_close=SLOT_CLOSE_HOURS[s],
                    night_service=int(c.night_service), _clinic_effect=c.clinic_effect, _week=week,
                ))
    df = pd.DataFrame(rows)
    demand = (SLOT_EFFECT[df.slot] + WEEKDAY_EFFECT[df.weekday] + 0.5 * df.holiday_adj
              + 6.0 * df.epi_weighted + df.dept_demand - 0.12 * df.density
              + df._clinic_effect + rng.normal(0, 0.35, len(df)))
    df["label"] = pd.qcut(demand, 4, labels=False)

    X = to_X(df)
    y = df["label"]
    train, test = df._week < 44, df._week >= 44
    params = dict(objective="multiclass", n_estimators=400, learning_rate=0.05, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  verbose=-1, random_state=42)
    model = lgb.LGBMClassifier(**params)
    model.fit(X[train], y[train])
    pred = model.predict(X[test])
    cm = confusion_matrix(y[test], pred, labels=[0, 1, 2, 3])
    explainer = shap.TreeExplainer(model)
    Xs = X[test].sample(3000, random_state=0)
    imp = _shap_abs_mean(explainer.shap_values(Xs), len(Xs))
    metrics = {
        "n_rows": len(df), "macro_f1": f1_score(y[test], pred, average="macro"),
        "accuracy": accuracy_score(y[test], pred),
        "confusion": cm / cm.sum(1, keepdims=True),
        "shap_global": sorted([(FEAT_KO[f], float(v)) for f, v in zip(FEATS, imp)], key=lambda t: -t[1]),
    }

    # ----- STAGE 1: 진료과 추천 -----
    texts, tlabels = [], []
    for d, sl in SYM.items():
        for s in sl:
            for p in rng.choice(PRE, 4, replace=False):
                for q in rng.choice(POST, 3, replace=False):
                    texts.append(p + s + q); tlabels.append(d)
    texts, tlabels = np.array(texts), np.array(tlabels)
    base = np.array([next(s for s in SYM[l] if s in t) for t, l in zip(texts, tlabels)])
    uniq = np.unique(base)
    uniq_lab = np.array([next(d for d, sl in SYM.items() if u in sl) for u in uniq])
    top1, top2 = [], []
    for tr_u, te_u in StratifiedKFold(5, shuffle=True, random_state=42).split(uniq, uniq_lab):
        tr, te = np.isin(base, uniq[tr_u]), np.isin(base, uniq[te_u])
        v, c = _new_nlp()
        c.fit(v.fit_transform(texts[tr]), tlabels[tr])
        order = np.argsort(-c.predict_proba(v.transform(texts[te])), 1)
        top1.append(np.mean(c.classes_[order[:, 0]] == tlabels[te]))
        top2.append(np.mean([t in c.classes_[o[:2]] for t, o in zip(tlabels[te], order)]))
    metrics["top1"], metrics["top2"] = float(np.mean(top1)), float(np.mean(top2))

    # 시연용 최종 모델: 전체 데이터로 재학습
    vec, clf = _new_nlp()
    clf.fit(vec.fit_transform(texts), tlabels)

    model_full = lgb.LGBMClassifier(**params)
    model_full.fit(X, y)

    return {"model": model_full, "explainer": shap.TreeExplainer(model_full), "vec": vec, "clf": clf,
            "clinics": clinics, "epi": epi, "metrics": metrics}


def _new_nlp():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3)), LogisticRegression(max_iter=2000, C=5)


def _shap_abs_mean(sv, n):
    sv = np.array(sv)
    if sv.ndim == 3 and sv.shape[0] == n:     # (n, feat, class)
        return np.abs(sv).mean(0).sum(1)
    return np.abs(sv).mean(1).sum(0)          # (class, n, feat)


def to_X(df):
    X = df[FEATS].copy()
    X["dept"] = pd.Categorical(X["dept"], categories=DEPTS)
    return X


# ---------------------------------------------------------------------
# 예측 함수 (대시보드에서 사용)
# ---------------------------------------------------------------------
def check_emergency(text):
    return [k for k in EMERGENCY if k in text]


# ---------------------------------------------------------------------
# 안전장치 강화: 급성 알레르기 반응(아나필락시스) 의심 판별
#   피부·점막 반응  +  호흡·순환·소화기 증상  → 응급 (119)
#   원인 노출(약·음식·벌 등) + 기도 증상       → 응급 (119)
#   원인 노출(약·음식·벌 등) + 피부 반응만     → 주의 (악화 시 119)
# ---------------------------------------------------------------------
ALLERGY_TRIGGER = ["약 먹", "약을 먹", "약 먹고", "주사 맞", "주사를 맞", "항생제", "진통제", "해열제",
                   "먹고 나서", "먹은 뒤", "먹고 나니", "땅콩", "견과", "새우", "게를", "갑각류", "복숭아",
                   "계란", "우유", "밀가루", "벌에", "벌한테", "쏘였", "조영제"]
ALLERGY_ITCH = ["가려", "가렵", "붉게", "빨갛", "울긋불긋"]      # 흔한 증상 → 원인 노출과 함께일 때만
ALLERGY_SKIN = ["두드러기", "발진",
                "입술이 부", "입술이 붓", "혀가 부", "혀가 붓", "눈이 부", "눈이 붓", "눈두덩",
                "얼굴이 부", "얼굴이 붓", "온몸이 부", "온몸이 붓"]
ALLERGY_AIRWAY = ["숨이 차", "숨이 막", "숨쉬", "숨 쉬", "숨이 가", "쌕쌕", "목이 조", "목이 막", "목이 붓", "목이 부"]
ALLERGY_SEVERE = ALLERGY_AIRWAY + ["침 삼키기", "어지러", "식은땀", "토하", "토할", "구토", "정신이 없", "핑 돌"]


def check_anaphylaxis(text):
    """반환: (level, 감지 표현)  level = 'emergency' | 'caution' | None"""
    t = text or ""
    trig = [k for k in ALLERGY_TRIGGER if k in t]
    skin = [k for k in ALLERGY_SKIN if k in t]
    if trig:
        skin += [k for k in ALLERGY_ITCH if k in t]
    severe = [k for k in ALLERGY_SEVERE if k in t]
    airway = [k for k in ALLERGY_AIRWAY if k in t]
    if skin and severe:                      # 피부 반응 + 호흡·순환·소화기 증상
        return "emergency", trig + skin + severe
    if trig and airway:                      # 원인 노출 직후 기도 증상 (벌 쏘임 후 목이 조임 등)
        return "emergency", trig + airway
    if trig and skin:                        # 원인 노출 + 피부 반응만
        return "caution", trig + skin
        return "caution", trig + skin
    return None, []


# 핵심 증상 사전 보정: 진료과가 사실상 확실한 단어가 있으면 그 과의 확률을 올림 (분류기 + 규칙 하이브리드)
# 글자 단위 분류기가 '치질→치과'처럼 글자 모양에 끌리는 오류를 막기 위함
DEPT_CUES = {
    "외과": ["치질", "항문", "베였", "종기", "곪았", "발톱이 살"],
    "치과": ["잇몸", "사랑니", "충치", "어금니", "이가 시", "이가 아", "이가 흔들"],
    "안과": ["눈곱", "다래끼", "충혈", "눈이 침침", "시력"],
    "산부인과": ["생리", "냉이", "질 쪽", "임신 테스트", "부정출혈"],
    "비뇨의학과": ["소변", "배뇨", "잔뇨", "고환"],
    "신경과": ["두통", "편두통", "머리가 지끈", "손이 떨", "기억력"],
}
CUE_BONUS = 0.6


def recommend_dept(bundle, text, k=2):
    p = bundle["clf"].predict_proba(bundle["vec"].transform([text]))[0].copy()
    classes = list(bundle["clf"].classes_)
    for d, cues in DEPT_CUES.items():
        if d in classes and any(c in text for c in cues):
            p[classes.index(d)] += CUE_BONUS
    p = p / p.sum()
    order = np.argsort(-p)[:k]
    return [(bundle["clf"].classes_[i], float(p[i])) for i in order]


def follow_up_question(top):
    (d1, p1), (d2, p2) = top[0], top[1]
    if p1 >= 0.45 and p1 - p2 >= 0.15:
        return None
    pair = {d1, d2}
    if pair == {"신경과", "정형외과"}:
        return "다치거나 특정 자세에서 심해지나요, 아니면 이유 없이 저리거나 떨리나요?"
    if "신경과" in pair and pair & {"이비인후과", "가정의학과", "내과"}:
        return "주변이 빙글빙글 도는 어지럼인가요, 두통이 주된 증상인가요, 아니면 열·몸살이 함께 있나요?"
    if pair == {"산부인과", "비뇨의학과"} or ("산부인과" in pair and "내과" in pair):
        return "소변 볼 때 불편한가요, 아니면 생리·분비물과 관련 있나요?"
    if pair == {"비뇨의학과", "내과"}:
        return "소변 볼 때 따끔하거나 자주 마려운가요?"
    if pair == {"외과", "피부과"}:
        return "상처나 만져지는 혹·종기가 있나요, 아니면 피부 표면의 발진·가려움인가요?"
    if pair == {"외과", "정형외과"}:
        return "피부가 찢어지거나 까진 상처인가요, 아니면 뼈·관절이 아픈가요?"
    if "안과" in pair:
        return "눈 자체(충혈·눈곱·시력)의 문제인가요?"
    if "치과" in pair:
        return "이나 잇몸이 아픈가요?"
    if "소아청소년과" in pair:
        return "진료받을 분이 어린이(만 15세 이하)인가요?"
    if pair & {"이비인후과"}:
        return "목·코·귀 증상이 가장 불편한가요, 아니면 열·몸살이 더 심한가요?"
    if "피부과" in pair:
        return "피부에 눈에 보이는 변화(발진·붉어짐 등)가 있나요?"
    if "정형외과" in pair:
        return "다치거나 무리한 뒤에 생긴 통증인가요?"
    return "발열이 동반되나요? 증상이 며칠째인가요?"


def date_features(date, holidays=()):
    doy = date.timetuple().tm_yday - 1
    week = min(51, doy // 7)
    month = date.month
    near = any(abs((date - h).days) == 1 for h in holidays)
    return week, month, int(near)


def predict_grid(bundle, dept, region, date, holidays=(), real=None, now=None):
    """후보 의원 × 시간대 혼잡 확률표 + 그날 진료 여부.
    real: 실제 의원 목록(DataFrame). 없으면 시뮬레이션 의원 사용.
    진료시간(t1s…t8c)이 있으면 휴무·진료 외 시간을 표시하고 추천에서 뺌."""
    holidays = tuple(holidays) or tuple(KR_HOLIDAYS)
    if real is not None and len(real):
        cand = real.assign(region=region).copy()
        if "hours_src" not in cand:
            cand["hours_src"] = ""
        for c_ in HOUR_COLS:
            if c_ not in cand:
                cand[c_] = ""
        miss = cand["hours_src"] != "nmc"
        for c_, v_ in DEFAULT_HOURS.items():
            cand.loc[miss, c_] = v_
        cand.loc[miss, "hours_src"] = "est"
    else:
        clinics = bundle["clinics"]
        cand = clinics[(clinics.dept == dept) & (clinics.region == region)]
        if cand.empty:                       # 해당 권역에 없으면 전체에서 가장 가까운(가상) 의원
            cand = clinics[clinics.dept == dept].head(4)
        hrs = pd.DataFrame([sim_hours(r.clinic_id, r.night_service) for r in cand.itertuples()], index=cand.index)
        cand = pd.concat([cand, hrs], axis=1).assign(hours_src="sim")
    week, month, hol = date_features(date, holidays)
    wd = min(date.weekday(), 5)
    now = now or _dt2.datetime.now()
    now_hhmm = now.hour * 100 + now.minute if date == now.date() else None   # 방문일이 오늘일 때만
    rows, meta, hours_map, src_map = [], [], {}, {}
    for _, c in cand.iterrows():
        g = bundle["epi"][c.region][week]
        h = hours_on(c, date)                                    # (시작, 종료) / 'closed' / None(정보 없음)
        known = h is not None
        night = int(c.night_service)
        if known:                                                # 평일에 20시 이후까지 하면 야간 진료
            night = int(any((_hhmm(c.get(f"t{d}c")) or 0) >= 2000 for d in range(1, 6)))
        for s in range(6):
            if not known and s == 5 and not c.night_service:
                continue                                         # 정보가 없으면 예전처럼 야간은 야간 진료 의원만
            if h == "closed":
                status = "휴무"
            elif now_hhmm is not None and now_hhmm >= SLOT_END[s]:
                status = "지난 시간"
            elif known and not (h[0] <= SLOT_TIME[s] < h[1]):
                status = "진료 외"
            else:
                status = "진료"
            to_close = SLOT_CLOSE_HOURS[s]
            if known and h != "closed":
                to_close = max(0.5, (h[1] // 100 + h[1] % 100 / 60) - (SLOT_TIME[s] // 100 + SLOT_TIME[s] % 100 / 60))
            rows.append(dict(weekday=wd, slot=s, holiday_adj=hol, month=month, dept=dept,
                             flu_growth=g[0], resp_growth=g[1], gi_growth=g[2], conj_growth=g[3],
                             dept_demand=season_demand(dept, month), density=c.density,
                             hours_to_close=to_close, night_service=night))
            meta.append((clinic_name(c), s, status, fmt_hours(h) + (" (추정)" if c.get("hours_src") == "est" else ""),
                         c.get("hours_src", "")))
        hours_map[clinic_name(c)] = {k: c.get(k, "") for k in HOUR_COLS}
        src_map[clinic_name(c)] = c.get("hours_src", "")
    X = to_X(pd.DataFrame(rows))
    P = bundle["model"].predict_proba(X)
    out = pd.DataFrame(meta, columns=["의원", "slot", "운영", "진료시간", "시간출처"])
    out["시간대"] = [SLOT_SHORT[s] for s in out.slot]
    out["예측"] = [LABELS[i] if st_ == "진료" else st_ for i, st_ in zip(P.argmax(1), out["운영"])]
    out["확률"] = P.max(1)
    out["혼잡점수"] = P @ np.arange(4)          # 0(여유) ~ 3(매우혼잡) 기대값
    out.loc[out["운영"] != "진료", "혼잡점수"] += 10   # 문 닫은 시간은 추천에서 제외 (맨 뒤로)
    out.loc[out["시간출처"] == "est", "혼잡점수"] += 5   # 진료시간이 확인된 의원을 먼저 (추정 의원은 그다음, 휴무는 맨 뒤)
    out.attrs["hours"] = hours_map
    out.attrs["src"] = src_map
    return out, X, P


def clinic_name(c):
    if "name" in c and isinstance(c["name"], str):
        return c["name"]                                     # 실제 의원 상호
    return f"{c.dept} 의원 {REGION_CODE[c.region]}-{c.clinic_id:03d}"


# ---------------------------------------------------------------------
# 실제 의원 목록: 건강보험심사평가원 병원정보서비스 (공공데이터포털 인증키 필요)
# ---------------------------------------------------------------------
import json as _json
import urllib.parse as _up
import urllib.request as _ur

HIRA_URL = "https://apis.data.go.kr/B551182/hospInfoServicev2/getHospBasisList"
# 심평원 진료과목코드 (치과는 종별코드 41 치과의원으로 조회)
DGSBJT_CD = {"내과": "01", "신경과": "02", "외과": "04", "정형외과": "05", "산부인과": "10",
             "소아청소년과": "11", "안과": "12", "이비인후과": "13", "피부과": "14",
             "비뇨의학과": "15", "가정의학과": "23"}


def _area_tokens(dong_text):
    """'서울 마포구 망원동' → 읍면동명 '망원동', 주소 확인용 ['마포구']"""
    toks = re.sub(r"\([^)]*\)", "", dong_text or "").split()
    emdong = toks[-1] if toks else ""
    region_toks = [t for t in toks[:-1] if t.endswith(("구", "시", "군"))]
    return emdong, region_toks


CLINIC_CACHE_DAYS = 7
CACHE_VER = "v2"          # 조회 방식이 바뀌면 올림 → 예전 방식으로 저장된 결과는 자동으로 무시


def _cache_path(dong_text, dept):
    import hashlib, pathlib
    d = pathlib.Path(__file__).resolve().parent / ".cache" / "clinics"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.md5(f"{CACHE_VER}|{dong_text}|{dept}".encode()).hexdigest() + ".csv")


def cached_clinics(dong_text, dept):
    """저장해 둔 실제 의원 목록(7일 이내). 없으면 None. 서버를 부르지 않으므로 즉시 반환."""
    import time as _t
    path = _cache_path(dong_text, dept)
    if path.exists() and _t.time() - path.stat().st_mtime < CLINIC_CACHE_DAYS * 86400:
        try:
            df = pd.read_csv(path, dtype={"tel": str, "addr": str, "name": str})
            if len(df):
                for col in ("tel", "addr", "url"):       # 빈 칸은 NaN(숫자)으로 읽히므로 빈 문자열로
                    if col in df:
                        df[col] = df[col].fillna("").astype(str)
                return df
        except Exception:
            pass
    return None


def fetch_real_clinics(service_key, dong_text, dept, rows=30, timeout=30, retries=3):
    """디스크 캐시(7일) → 없으면 심평원 호출(시간 초과 시 최대 3번) → 성공하면 캐시에 저장.
    화면을 멈추지 않도록 대시보드에서는 백그라운드 스레드로 호출함."""
    path = _cache_path(dong_text, dept)
    df = cached_clinics(dong_text, dept)
    if df is not None:
        return df, ""
    def _try(center=None):
        m = ""
        for _ in range(retries):
            d, m = _fetch_real_clinics_once(service_key, dong_text, dept, rows, timeout, center=center)
            if len(d) or ("Timeout" not in m and "timed out" not in m):
                break                                   # 성공했거나, 시간 초과가 아니면 재시도해도 같은 결과
        return d, m

    df, msg = _try()
    if df.empty and "호출 실패" not in msg:
        # 그 동에 해당 과 의원이 없음 → 동네 중심 좌표 반경 2km로 넓혀서 다시 찾기
        center = _dong_center(service_key, dong_text, dept)
        if center:
            df, msg2 = _try(center)
            if len(df):
                df["scope"] = "반경 2km"
            else:
                msg = msg2 or msg
    if len(df):
        try:
            df.to_csv(path, index=False)
        except Exception:
            pass
        return df, ""
    return pd.DataFrame(), msg


def _dong_center(service_key, dong_text, dept):
    """동네 중심 좌표: 이미 받아 둔 그 동의 다른 과 의원 위치 평균. 없으면 내과로 한 번 조회."""
    for d in ["내과"] + [x for x in DEPTS if x not in ("내과", dept)]:
        p = _cache_path(dong_text, d)
        if p.exists():
            try:
                c = pd.read_csv(p)
                c = c[c.get("scope", pd.Series(dtype=str)).isna()] if "scope" in c else c
                c = c.dropna(subset=["lat", "lng"])
                if len(c):
                    return float(c.lat.mean()), float(c.lng.mean())
            except Exception:
                pass
    if dept != "내과":
        c, _ = fetch_real_clinics(service_key, dong_text, "내과")
        if len(c) and "lat" in c:
            c = c.dropna(subset=["lat", "lng"])
            if len(c):
                return float(c.lat.astype(float).mean()), float(c.lng.astype(float).mean())
    return None


def _fetch_real_clinics_once(service_key, dong_text, dept, rows=30, timeout=15, center=None, radius=2000):
    """해당 동네·진료과의 실제 의원 목록. 실패하면 (빈 DataFrame, 사유).
    center=(lat, lng)를 주면 동 이름 대신 그 좌표 반경 radius(m) 안에서 찾음."""
    emdong, region_toks = _area_tokens(dong_text)
    if not service_key or not emdong:
        return pd.DataFrame(), "인증키 또는 동네 이름이 없습니다."
    params = {"serviceKey": service_key, "numOfRows": rows, "pageNo": 1, "_type": "json"}
    if center:
        params.update({"xPos": center[1], "yPos": center[0], "radius": radius})
        region_toks = []                           # 반경 검색은 주소 필터 불필요
    else:
        params["emdongNm"] = emdong
    if dept == "치과":
        params["clCd"] = "51"                      # 치과의원 (41은 치과병원)
    else:
        params["clCd"] = "31"                      # 의원
        params["dgsbjtCd"] = DGSBJT_CD.get(dept, "")
    url = HIRA_URL + "?" + _up.urlencode(params)
    try:
        with _ur.urlopen(url, timeout=timeout) as r:
            raw = r.read().decode("utf-8")
        data = _json.loads(raw)
        body = data["response"]["body"]
        items = body.get("items") or {}
        items = items.get("item", []) if isinstance(items, dict) else []
        if isinstance(items, dict):
            items = [items]
    except Exception as e:  # 네트워크, 인증키 오류(XML 응답), 형식 변경 등
        detail = str(e).replace(service_key, "***")[:120]
        return pd.DataFrame(), f"심평원 API 호출 실패: {type(e).__name__} {detail}"
    recs = []
    for it in items:
        addr = it.get("addr", "")
        if region_toks and not any(t in addr for t in region_toks):
            continue                                # 같은 이름의 다른 지역 동 제외
        recs.append({"name": it.get("yadmNm", ""), "addr": addr, "tel": it.get("telno", ""),
                     "lat": it.get("YPos"), "lng": it.get("XPos"), "url": it.get("hospUrl", "")})
    df = pd.DataFrame(recs)
    if df.empty:
        return df, f"‘{emdong}’에서 {dept} 의원을 찾지 못했습니다."
    df = df.drop_duplicates("name").reset_index(drop=True)
    # 상호에 진료과 이름이 들어간 의원을 먼저 (예: 내과 검색 시 '○○내과의원' 우선, 마취통증의학과 등은 뒤로)
    df["_rel"] = df["name"].str.contains(dept.replace("의학과", "").replace("청소년과", "")).astype(int)
    df = df.sort_values("_rel", ascending=False, kind="stable").drop(columns="_rel").head(30).reset_index(drop=True)
    df["density"] = min(len(df), 10)               # 같은 동네 동일 진료과 의원 수
    df["night_service"] = 0                         # 야간 진료 여부: 국립중앙의료원 진료시간 API 연결 시 갱신
    df["dept"] = dept
    df["clinic_id"] = range(len(df))
    return df, ""


def explain_row(bundle, X_row, cls, top=4):
    sv = np.array(bundle["explainer"].shap_values(X_row))
    if sv.ndim == 3 and sv.shape[0] == 1:
        vals = sv[0, :, cls]
    else:
        vals = sv[cls][0]
    order = np.argsort(-np.abs(vals))[:top]
    return [(FEAT_KO[FEATS[i]], float(vals[i])) for i in order]


def symptom_card(text, meds=""):
    found = [k for k, kws in SYMPTOM_KEYWORDS.items() if any(w in text for w in kws)]
    onset = next((label for label, kw in ONSET if kw in text), "입력 없음")
    m = re.search(r"(\d+)\s*일", text)
    if onset == "입력 없음" and m:
        onset = f"{m.group(1)}일 전부터"
    return {
        "시작 시점": onset,
        "주요 증상": found[0] if found else "직접 입력 내용 참고",
        "동반 증상": ", ".join(found[1:]) if len(found) > 1 else "없음",
        "복용 중인 약": meds.strip() or "없음",
        "환자 표현": text.strip(),
    }


# ---------------------------------------------------------------------
# 원클릭 연결: 네이버 지도 · 캘린더 알림
# ---------------------------------------------------------------------
from urllib.parse import quote
import datetime as _dt

SLOT_START = [(8, 30), (10, 30), (13, 30), (15, 30), (18, 30), (20, 30)]   # 시간대별 대표 방문 시각


def naver_map_links(query, appname, lat=None, lng=None, name=None):
    """네이버 지도 연결 URL.
    - 좌표가 있으면(실데이터: 심평원 병·의원 좌표) 대중교통 길찾기 딥링크
    - 없으면 '동네 + 진료과' 검색 딥링크
    app : 네이버 지도 앱(nmap://)  /  web : 앱이 없을 때 쓰는 웹 지도
    """
    a = quote(appname, safe="")
    links = {
        "app_search": f"nmap://search?query={quote(query)}&appname={a}",
        "web_search": f"https://map.naver.com/p/search/{quote(query)}",
    }
    path = f"search?query={quote(query)}&appname={a}"
    if lat is not None and lng is not None:
        dname = quote(name or query)
        path = f"route/public?dlat={lat}&dlng={lng}&dname={dname}&appname={a}"
        links["app_search"] = "nmap://" + path
    # 안드로이드 크롬은 nmap:// 대신 intent:// 형식이어야 안정적으로 열림.
    # 앱이 없으면 browser_fallback_url(웹 지도)로 이동
    links["android"] = (f"intent://{path}#Intent;scheme=nmap;action=android.intent.action.VIEW;"
                        f"category=android.intent.category.BROWSABLE;package=com.nhn.android.nmap;"
                        f"S.browser_fallback_url={quote(links['web_search'], safe='')};end")
    links["ios"] = links["app_search"]
    return links


def device_type(user_agent):
    ua = (user_agent or "").lower()
    if "android" in ua:
        return "android"
    if any(k in ua for k in ("iphone", "ipad", "ipod")):
        return "ios"
    return "pc"


def visit_ics(date, slot, clinic, dept, card_text, remind_min=30):
    """권장 방문 시각 일정 + N분 전 알림 (.ics, 아이폰·갤럭시·구글 캘린더 공통)."""
    h, m = SLOT_START[slot]
    start = _dt.datetime(date.year, date.month, date.day, h, m)
    end = start + _dt.timedelta(minutes=60)
    fmt = "%Y%m%dT%H%M%S"
    desc = card_text.replace("\n", "\\n")
    return "\r\n".join([
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//DoctorPass//KO",
        "BEGIN:VEVENT",
        f"UID:{start.strftime(fmt)}-{abs(hash(clinic))}@doctorpass",
        f"DTSTAMP:{_dt.datetime.now().strftime(fmt)}",
        f"DTSTART;TZID=Asia/Seoul:{start.strftime(fmt)}",
        f"DTEND;TZID=Asia/Seoul:{end.strftime(fmt)}",
        f"SUMMARY:[닥터패스] {dept} 방문 — {clinic}",
        f"DESCRIPTION:{desc}",
        "BEGIN:VALARM", f"TRIGGER:-PT{remind_min}M", "ACTION:DISPLAY",
        f"DESCRIPTION:{remind_min}분 뒤 권장 방문 시간입니다", "END:VALARM",
        "END:VEVENT", "END:VCALENDAR", "",
    ])


# =====================================================================
# 진료시간 · 휴무 (국립중앙의료원 전국 병·의원 찾기 서비스 + 공휴일)
# =====================================================================
import datetime as _dt2
import xml.etree.ElementTree as _ET

# 2026 공휴일 (대체공휴일·지방선거일 포함). 의원 다수가 휴진하는 날
KR_HOLIDAYS = {
    _dt2.date(2026, 1, 1): "신정", _dt2.date(2026, 2, 16): "설날 연휴", _dt2.date(2026, 2, 17): "설날",
    _dt2.date(2026, 2, 18): "설날 연휴", _dt2.date(2026, 3, 1): "삼일절", _dt2.date(2026, 3, 2): "대체공휴일(삼일절)",
    _dt2.date(2026, 5, 1): "노동절", _dt2.date(2026, 5, 5): "어린이날", _dt2.date(2026, 5, 24): "부처님오신날",
    _dt2.date(2026, 5, 25): "대체공휴일(부처님오신날)", _dt2.date(2026, 6, 3): "전국동시지방선거",
    _dt2.date(2026, 6, 6): "현충일", _dt2.date(2026, 7, 17): "제헌절", _dt2.date(2026, 8, 15): "광복절",
    _dt2.date(2026, 8, 17): "대체공휴일(광복절)", _dt2.date(2026, 9, 24): "추석 연휴", _dt2.date(2026, 9, 25): "추석",
    _dt2.date(2026, 9, 26): "추석 연휴", _dt2.date(2026, 10, 3): "개천절", _dt2.date(2026, 10, 5): "대체공휴일(개천절)",
    _dt2.date(2026, 10, 9): "한글날", _dt2.date(2026, 12, 25): "성탄절",
}
SLOT_TIME = [830, 1030, 1330, 1530, 1830, 2030]          # 시간대별 대표 방문 시각 (HHMM)
SLOT_END = [900, 1200, 1400, 1700, 1900, 2200]           # 시간대 끝 시각: 오늘 이 시각이 지났으면 '지난 시간'
DAY_NAMES = ["", "월", "화", "수", "목", "금", "토", "일", "공휴일"]
HOUR_COLS = [f"t{d}{x}" for d in range(1, 9) for x in ("s", "c")]


def day_code(date):
    """국립중앙의료원 요일 코드: 월=1 … 일=7, 공휴일=8"""
    return 8 if date in KR_HOLIDAYS else date.weekday() + 1


def sim_hours(clinic_id, night_service):
    """시뮬레이션 의원용 일반적인 진료시간 (의원 번호로 고정 생성)."""
    r = np.random.default_rng(10_000 + int(clinic_id))
    h = {}
    open_, close = ("0900", "1800") if r.random() < 0.6 else ("0930", "1830")
    if night_service:
        close = "2100"
    for d in range(1, 6):
        h[f"t{d}s"], h[f"t{d}c"] = open_, close
    h["t6s"], h["t6c"] = ("0900", "1300") if r.random() < 0.75 else ("", "")      # 토요일 오전 진료가 흔함
    h["t7s"], h["t7c"] = ("1000", "1400") if r.random() < 0.08 else ("", "")      # 일요일 진료는 드묾
    h["t8s"], h["t8c"] = ("1000", "1400") if r.random() < 0.05 else ("", "")      # 공휴일 진료는 더 드묾
    return h


# 진료시간 자료가 없는 실제 의원에 쓰는 일반적인 동네 의원 진료시간 (추정)
DEFAULT_HOURS = {**{f"t{d}s": "0900" for d in range(1, 6)}, **{f"t{d}c": "1800" for d in range(1, 6)},
                 "t6s": "0900", "t6c": "1300", "t7s": "", "t7c": "", "t8s": "", "t8c": ""}


def open_status(row, date, now=None, estimated=False):
    """방문일 운영 상태 문구. 방문일이 오늘이면 지금 시각 기준."""
    h = hours_on(row, date)
    tag = "(추정)" if estimated else ""
    if h in (None, "closed"):
        return f"🔴 휴무{tag}"
    now = now or _dt2.datetime.now()
    if date == now.date():
        t = now.hour * 100 + now.minute
        if t < h[0]:
            return f"🟡 진료 전{tag} · {h[0] // 100:02d}:{h[0] % 100:02d} 시작"
        if t >= h[1]:
            return f"⚫ 오늘 진료 종료{tag}"
        return f"🟢 지금 진료 중{tag}"
    return f"🟢 정상 진료{tag}"


def _hhmm(v):
    try:
        v = str(v).strip()
        if not v or v.lower() == "nan":
            return None
        return int(float(v))
    except Exception:
        return None


def hours_on(row, date):
    """그날 진료시간 (시작, 종료) HHMM. 휴무면 'closed', 정보가 없으면 None."""
    if not any(c in row and _hhmm(row.get(c)) for c in HOUR_COLS):
        return None
    d = day_code(date)
    s, c = _hhmm(row.get(f"t{d}s")), _hhmm(row.get(f"t{d}c"))
    if not s or not c or c <= s:
        return "closed"
    return s, c


def fmt_hours(h):
    if h is None:
        return "정보 없음"
    if h == "closed":
        return "휴무"
    return f"{h[0] // 100:02d}:{h[0] % 100:02d}~{h[1] // 100:02d}:{h[1] % 100:02d}"


def next_open_day(row, date, days=7):
    """date 다음날부터 days일 안에서 가장 가까운 진료일과 그날 진료시간."""
    for k in range(1, days + 1):
        d = date + _dt2.timedelta(days=k)
        h = hours_on(row, d)
        if h not in (None, "closed"):
            return d, h
    return None, None


NMC_URL = "https://apis.data.go.kr/B552657/HsptlAsembySearchService/getHsptlMdcncListInfoInqire"


def _norm_name(s):
    return re.sub(r"[\s()·\-]", "", str(s or ""))


def _hours_cache_path(sido, sggu):
    import hashlib, pathlib
    d = pathlib.Path(__file__).resolve().parent / ".cache" / "hours"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.md5(f"{CACHE_VER}|{sido}|{sggu}".encode()).hexdigest() + ".csv")


def cached_hours(sido, sggu):
    import time as _t
    p = _hours_cache_path(sido, sggu)
    if p.exists() and _t.time() - p.stat().st_mtime < CLINIC_CACHE_DAYS * 86400:
        try:
            return pd.read_csv(p, dtype=str).fillna("")
        except Exception:
            return None
    return None


def fetch_nmc_hours(service_key, sido, sggu, rows=1000, max_pages=6, timeout=40):
    """시군구 단위로 전체 병·의원 진료시간을 받아 저장 (7일). 반환: (DataFrame, 메시지)"""
    df = cached_hours(sido, sggu)
    if df is not None:
        return df, ""
    recs, total = [], None
    for page in range(1, max_pages + 1):
        params = {"serviceKey": service_key, "Q0": sido, "Q1": sggu, "pageNo": page, "numOfRows": rows}
        url = NMC_URL + "?" + _up.urlencode(params)
        try:
            with _ur.urlopen(url, timeout=timeout) as r:
                raw = r.read()
            root = _ET.fromstring(raw)
        except Exception as e:
            return pd.DataFrame(), f"국립중앙의료원 API 호출 실패: {type(e).__name__} {str(e).replace(service_key, '***')[:80]}"
        code = (root.findtext(".//resultCode") or "").strip()
        if code and code not in ("00", "0000"):
            return pd.DataFrame(), f"국립중앙의료원 API 오류: {(root.findtext('.//resultMsg') or code).strip()}"
        if root.find(".//returnAuthMsg") is not None:
            return pd.DataFrame(), f"국립중앙의료원 API 오류: {root.findtext('.//returnAuthMsg')}"
        for it in root.iter("item"):
            rec = {"name": it.findtext("dutyName") or "", "tel": it.findtext("dutyTel1") or "",
                   "addr": it.findtext("dutyAddr") or "",
                   "eryn": (it.findtext("dutyEryn") or "").strip(),        # 응급실 운영 여부 (1=운영)
                   "div": (it.findtext("dutyDivNam") or "").strip()}       # 병원·의원 구분
            for d in range(1, 9):
                rec[f"t{d}s"] = it.findtext(f"dutyTime{d}s") or ""
                rec[f"t{d}c"] = it.findtext(f"dutyTime{d}c") or ""
            recs.append(rec)
        total = int((root.findtext(".//totalCount") or "0").strip() or 0)
        if page * rows >= total:
            break
    df = pd.DataFrame(recs)
    if df.empty:
        return df, f"국립중앙의료원: {sido} {sggu} 결과 없음"
    try:
        df.to_csv(_hours_cache_path(sido, sggu), index=False)
    except Exception:
        pass
    return df, ""


def tonight_places(hours_df, now=None, dept=None, k=5):
    """'지금 갈 수 있는 곳' — 지금 시각 이후에도 문 여는 곳.
    반환: (야간·휴일 진료 의원 DataFrame, 응급실 운영 병원 DataFrame). 자료가 없으면 (None, None)."""
    if hours_df is None or len(hours_df) == 0:
        return None, None
    now = now or _dt2.datetime.now()
    today, t = now.date(), now.hour * 100 + now.minute
    off_day = today.weekday() >= 5 or today in KR_HOLIDAYS
    night, er = [], []
    for _, r in hours_df.iterrows():
        name = str(r.get("name", ""))
        rec = {"name": name, "tel": str(r.get("tel", "") or ""), "addr": str(r.get("addr", "") or "")}
        if str(r.get("eryn", "")).strip() == "1":
            er.append(rec)
            continue
        if not (name.endswith("의원") or "의원" in str(r.get("div", ""))):
            continue                                   # 야간 목록은 동네 의원만
        h = hours_on(r, today)
        if h in (None, "closed") or h[1] <= t + 30:  # 이미 끝났거나 30분 안에 끝남
            continue
        if not off_day and h[1] < 2000:              # 평일에는 저녁 8시 넘어서까지 하는 곳만 '야간'
            continue
        rec.update(hours=fmt_hours(h), close=h[1], open_now=h[0] <= t, match=bool(dept and dept in name))
        night.append(rec)
    nd = pd.DataFrame(night)
    if not nd.empty:
        nd = nd.sort_values(["match", "open_now", "close"], ascending=[False, False, False]).head(k)
    ed = pd.DataFrame(er).head(k) if er else pd.DataFrame()
    return nd, ed


def sido_sggu(addr):
    """심평원 주소 '서울특별시 강남구 …' → ('서울특별시', '강남구')"""
    t = str(addr or "").split()
    return (t[0], t[1]) if len(t) >= 2 else (None, None)


def attach_hours(clinics, hours_df):
    """실제 의원에 진료시간 붙이기: 상호(공백 제거) 일치 → 전화번호 일치 순. 못 찾으면 비워 둠."""
    out = clinics.copy()
    for c in HOUR_COLS:
        out[c] = ""
    out["hours_src"] = ""
    if hours_df is None or hours_df.empty:
        return out
    by_name = {}
    for _, h in hours_df.iterrows():
        by_name.setdefault(_norm_name(h["name"]), []).append(h)
    by_tel = {re.sub(r"\D", "", str(h["tel"])): h for _, h in hours_df.iterrows() if re.sub(r"\D", "", str(h["tel"]))}
    for i, r in out.iterrows():
        cands = by_name.get(_norm_name(r["name"]), [])
        tel = re.sub(r"\D", "", str(r.get("tel", "")))
        h = None
        if len(cands) == 1:
            h = cands[0]
        elif len(cands) > 1:
            h = next((c for c in cands if re.sub(r"\D", "", str(c["tel"])) == tel), cands[0])
        elif tel and tel in by_tel:
            h = by_tel[tel]
        if h is not None:
            for c in HOUR_COLS:
                out.at[i, c] = str(h.get(c, "") or "")
            out.at[i, "hours_src"] = "nmc"
    return out


# =====================================================================
# 진료과별 방문 준비물 (진단이 아닌 일반적인 방문 준비 안내)
# =====================================================================
PREP_COMMON = [
    "신분증 (모바일 신분증 가능) — 병·의원 진료 시 본인 확인",
    "복용 중인 약 이름·용량 (약 봉투나 처방전 사진도 좋아요)",
    "증상 요약 카드 (언제부터·어떤 증상인지)",
    "이전 진료·검사 결과가 있다면 함께",
]
PREP_BY_DEPT = {
    "내과": ["체온·증상 기록 (언제 몇 도였는지)", "복통·설사라면 최근 먹은 음식 메모",
            "피검사 가능성이 있으면 금식이 필요한지 미리 전화로 확인"],
    "소아청소년과": ["아이 체온 기록 (시간별)", "먹인 해열제 종류·시간 메모", "아기수첩·예방접종 기록",
                "여벌 옷·기저귀·물티슈"],
    "이비인후과": ["증상이 며칠째인지, 콧물·가래 색 메모", "귀 증상이면 이전 청력 검사 결과",
              "목이 아프면 침 삼킬 때 불편한 정도 메모"],
    "가정의학과": ["최근 건강검진 결과지", "집에서 잰 혈압·혈당 기록", "불편한 증상 목록 (여러 개면 순서대로)"],
    "피부과": ["발진·상처 사진 (처음과 지금 비교)", "최근 새로 쓴 화장품·세제·약 이름",
            "얼굴 진료면 화장을 지우고 방문"],
    "정형외과": ["다친 상황·아픈 자세 메모", "이전 X-ray·MRI 영상(CD)이 있으면 지참",
              "아픈 부위를 걷어 보이기 쉬운 편한 옷"],
    "외과": ["상처는 깨끗한 거즈로 덮어서 방문", "마지막 파상풍 예방접종 시기 (기억나면)",
            "혹·멍울이면 크기 변화 메모"],
    "안과": ["콘택트렌즈는 빼고 안경 착용, 렌즈 케이스 지참", "동공을 키우는 검사를 할 수 있어 운전은 피하기",
            "눈곱·충혈이 언제부터인지 메모"],
    "치과": ["양치하고 방문", "아픈 치아 위치, 찬 것·뜨거운 것에 반응하는지 메모",
            "이전 치과 치료 기록이 있으면 함께"],
    "산부인과": ["마지막 생리 시작일과 평소 주기", "임신 가능성 여부",
              "진료 전에는 질 세정제 사용을 피하기"],
    "비뇨의학과": ["소변 검사를 할 수 있어 도착 직전에 화장실 가지 않기", "하루 소변 횟수·불편한 증상 메모",
              "혈뇨가 있었다면 언제였는지"],
    "신경과": ["두통·어지럼 일지 (언제 시작, 얼마나 지속, 강도)", "증상이 생긴 상황 (자세, 시간대) 메모",
            "이전 뇌 영상 검사 결과가 있으면 지참"],
}


def visit_prep(dept, meds=""):
    """공통 + 진료과별 준비물. 복용 중인 약을 입력했으면 그 약 이름을 넣어 줌."""
    common = list(PREP_COMMON)
    meds = (meds or "").strip()
    if meds:
        common[1] = f"복용 중인 약: {meds} — 이름·용량 메모 (약 봉투나 처방전 사진도 좋아요)"
    return common, PREP_BY_DEPT.get(dept, [])
