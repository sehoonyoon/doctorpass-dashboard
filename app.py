"""
닥터패스 시연 대시보드 (Streamlit)
실행:  streamlit run app.py
"""
import datetime as dt
import os as _os_tz, time as _time_tz
_os_tz.environ["TZ"] = "Asia/Seoul"          # 서버가 어디 있든 '지금 시각'은 한국 시간 기준
try:
    _time_tz.tzset()
except AttributeError:                       # Windows에는 tzset이 없음 (로컬 PC는 원래 한국 시간)
    pass
import pandas as pd
import streamlit as st
import altair as alt
import html as _html
import importlib
import doctorpass_core as C
C = importlib.reload(C)   # 모델 파일을 고쳐도 재시작 없이 새 함수가 반영되게 (학습 결과는 캐시 유지)

st.set_page_config(page_title="닥터패스 — 진료과 매칭 · 대기 병목 예측", layout="wide")

LABEL_COLOR = {"여유": "#0E8F80", "보통": "#9BB4CC", "혼잡": "#EA8A3C", "매우혼잡": "#C2410C"}
LABEL_TEXT = {"여유": "white", "보통": "#1B2A3A", "혼잡": "#1B2A3A", "매우혼잡": "white"}
HOLIDAYS_2026 = list(C.KR_HOLIDAYS)   # 대체공휴일·지방선거일 포함 (doctorpass_core.KR_HOLIDAYS)
# 지도 연결용 동네 목록 (구 → 동). 목록에 없으면 '직접 입력'
NEIGHBORHOODS = {
    "서울 강남구": ["역삼동", "삼성동", "대치동", "논현동", "압구정동", "개포동"],
    "서울 서초구": ["서초동", "반포동", "방배동", "양재동", "잠원동"],
    "서울 송파구": ["잠실동", "가락동", "문정동", "방이동", "석촌동"],
    "서울 강동구": ["천호동", "명일동", "고덕동", "암사동", "길동"],
    "서울 마포구": ["합정동", "망원동", "연남동", "서교동", "공덕동", "상암동"],
    "서울 용산구": ["이태원동", "한남동", "후암동", "청파동"],
    "서울 성동구": ["성수동1가", "성수동2가", "왕십리동", "금호동", "옥수동"],
    "서울 광진구": ["자양동", "구의동", "화양동", "군자동"],
    "서울 종로구": ["혜화동", "종로1가", "평창동", "부암동"],
    "서울 중구": ["명동", "신당동", "을지로동", "회현동"],
    "서울 동대문구": ["회기동", "청량리동", "전농동", "장안동", "이문동"],
    "서울 성북구": ["안암동", "길음동", "돈암동", "정릉동"],
    "서울 노원구": ["상계동", "중계동", "하계동", "공릉동", "월계동"],
    "서울 도봉구": ["창동", "쌍문동", "방학동", "도봉동"],
    "서울 강북구": ["미아동", "수유동", "번동"],
    "서울 은평구": ["불광동", "응암동", "녹번동", "진관동"],
    "서울 서대문구": ["신촌동", "연희동", "홍제동", "북가좌동"],
    "서울 영등포구": ["여의도동", "영등포동", "당산동", "문래동", "신길동"],
    "서울 동작구": ["사당동", "노량진동", "흑석동", "상도동"],
    "서울 관악구": ["신림동", "봉천동", "남현동"],
    "서울 구로구": ["구로동", "신도림동", "개봉동", "고척동"],
    "서울 금천구": ["가산동", "독산동", "시흥동"],
    "서울 강서구": ["화곡동", "등촌동", "마곡동", "발산동"],
    "서울 양천구": ["목동", "신정동", "신월동"],
    "경기 수원시": ["인계동", "영통동", "매탄동", "권선동", "광교동", "정자동(수원)"],
    "경기 성남시": ["분당동", "정자동", "서현동", "판교동", "야탑동", "수내동", "위례동(성남)"],
    "경기 고양시": ["일산동", "주엽동", "화정동", "백석동", "행신동", "삼송동", "탄현동"],
    "경기 용인시": ["풍덕천동", "죽전동", "동백동", "기흥동", "보정동", "신갈동", "역북동"],
    "경기 부천시": ["중동", "상동", "소사동", "송내동", "역곡동"],
    "경기 안산시": ["고잔동", "중앙동", "선부동", "본오동", "사동"],
    "경기 안양시": ["평촌동", "안양동", "비산동", "호계동", "범계"],
    "경기 남양주시": ["다산동", "별내동", "호평동", "평내동", "진접읍", "화도읍"],
    "경기 화성시": ["동탄", "병점동", "봉담읍", "향남읍", "남양읍"],
    "경기 평택시": ["비전동", "고덕동", "세교동(평택)", "송탄", "안중읍"],
    "경기 의정부시": ["의정부동", "민락동", "신곡동", "호원동", "가능동"],
    "경기 시흥시": ["정왕동", "배곧동", "은행동", "대야동", "목감동"],
    "경기 파주시": ["운정", "금촌동", "교하동", "문산읍"],
    "경기 김포시": ["장기동", "구래동", "사우동", "풍무동", "고촌읍"],
    "경기 광명시": ["철산동", "하안동", "소하동", "광명동"],
    "경기 광주시": ["경안동", "태전동", "오포읍", "초월읍"],
    "경기 군포시": ["산본동", "당동", "금정동"],
    "경기 하남시": ["미사", "덕풍동", "신장동", "위례동(하남)"],
    "경기 오산시": ["오산동", "원동", "궐동", "세교동(오산)"],
    "경기 이천시": ["중리동", "창전동", "부발읍", "증포동"],
    "경기 안성시": ["공도읍", "석정동", "당왕동"],
    "경기 의왕시": ["내손동", "오전동", "포일동"],
    "경기 양주시": ["옥정동", "덕정동", "광사동", "백석읍", "회천"],
    "경기 구리시": ["인창동", "교문동", "수택동", "갈매동"],
    "경기 포천시": ["소흘읍", "포천동", "선단동"],
    "경기 여주시": ["여흥동", "중앙동(여주)", "가남읍"],
    "경기 동두천시": ["생연동", "지행동", "송내동(동두천)", "보산동"],
    "경기 과천시": ["중앙동(과천)", "별양동", "부림동"],
    "경기 가평군": ["가평읍", "청평면"],
    "경기 양평군": ["양평읍", "용문면"],
    "경기 연천군": ["전곡읍", "연천읍"],
    "인천": ["송도동", "구월동", "부평동", "청라동"],
    "부산": ["서면", "해운대동", "센텀동", "광안동"],
    "대구": ["동성로", "수성동", "범어동"],
    "대전": ["둔산동", "유성동", "봉명동"],
    "광주": ["상무동", "충장동", "첨단동"],
}
ALL_DONGS = [f"{gu} {d}" for gu, ds in NEIGHBORHOODS.items() for d in ds]

# 동네 → 감염병 유행 지표 권역 (시뮬레이션의 권역 0~4에 대응. 실데이터에서는 질병관리청 지역 단위로 교체)
REGION_LABEL = ["서울권", "경기권", "인천권", "영남권", "충청·호남권"]
REGION_KEYWORDS = [
    ["서울"],
    ["경기", "수원", "성남", "분당", "판교", "고양", "일산", "용인", "기흥", "수지", "부천", "안양", "평촌",
     "화성", "동탄", "평택", "송탄", "의정부", "남양주", "다산", "별내", "김포", "파주", "운정", "시흥", "배곧",
     "안산", "광명", "하남", "미사", "구리", "군포", "산본", "의왕", "오산", "이천", "안성", "양주", "옥정",
     "포천", "여주", "동두천", "과천", "가평", "양평", "연천"],
    ["인천", "송도", "청라", "부평", "검단"],
    ["부산", "대구", "울산", "창원", "김해", "포항", "경주", "구미", "진주", "해운대", "서면", "수성"],
    ["대전", "광주", "세종", "청주", "천안", "전주", "목포", "여수", "순천", "둔산", "유성"],
]


def clean_dong(dong):
    """'위례동(하남)' 같은 화면용 구분 표기를 지도 검색어에서 제거."""
    import re as _re
    return _re.sub(r"\([^)]*\)", "", dong or "").strip()


def region_of(dong):
    """동네 이름으로 권역 판별. 판별이 안 되면 (서울권, False)."""
    for i, kws in enumerate(REGION_KEYWORDS):
        if any(k in (dong or "") for k in kws):
            return i, True
    return 0, False
EXAMPLES = ["어제부터 배가 살살 아프고 열이 나요", "아이가 열이 나고 기침을 해요",
            "며칠째 목이 따끔거리고 콧물이 나요", "무릎이 시큰거려요", "얼굴에 두드러기가 났어요",
            "소변 볼 때 따끔거리고 자주 마려워요", "눈이 빨갛고 눈곱이 껴요", "어금니가 욱신욱신 아파요",
            "머리가 지끈거리고 어지러워요", "손을 칼에 베였어요", "생리통이 너무 심해요",
            "새우 먹고 입술이 부었어요", "약 먹고 나서 두드러기가 나고 숨이 차요"]


import hashlib
import pathlib

# 모델 파일 내용이 바뀌면 버전이 달라져 자동으로 다시 학습 (예전 모델이 캐시에 남아 생기는 오류 방지)
CORE_VERSION = hashlib.md5(pathlib.Path(C.__file__).read_bytes()).hexdigest()


@st.cache_resource(show_spinner="모델 학습 중… (모델이 바뀌었을 때만, 약 40초)", max_entries=1)
def load(version):
    return C.build_and_train()


bundle = load(CORE_VERSION)

# 심평원 병원정보서비스 인증키 (.streamlit/secrets.toml 의 HIRA_SERVICE_KEY). 없으면 시뮬레이션 의원 사용
try:
    HIRA_KEY = st.secrets.get("HIRA_SERVICE_KEY", "")
except Exception:
    HIRA_KEY = ""
import os as _os
HIRA_KEY = HIRA_KEY or _os.environ.get("HIRA_SERVICE_KEY", "")


from concurrent.futures import ThreadPoolExecutor


@st.cache_resource
def _fetch_pool():
    # 심평원 호출을 화면 뒤에서 처리하는 작업자 3개 + 진행 중인 작업 목록 (재실행돼도 유지)
    return {"pool": ThreadPoolExecutor(max_workers=3), "jobs": {}}


def clinic_status(key, dong_text, dept, start=True):
    """실제 의원 목록 상태. 반환: (DataFrame|None, 'ready'|'loading'|'failed'|'idle', 메시지)
    저장본이 있으면 즉시 ready, 없으면 백그라운드로 받기 시작하고 loading."""
    df = C.cached_clinics(dong_text, dept)
    if df is not None:
        return df, "ready", ""
    box = _fetch_pool()
    job = box["jobs"].get((dong_text, dept))
    if job is None:
        if not start:
            return None, "idle", ""
        job = box["pool"].submit(C.fetch_real_clinics, key, dong_text, dept)
        box["jobs"][(dong_text, dept)] = job
    if not job.done():
        return None, "loading", ""
    try:
        df, msg = job.result()
    except Exception as e:
        df, msg = pd.DataFrame(), f"{type(e).__name__}"
    if len(df):
        return df, "ready", ""
    return None, "failed", msg


def retry_clinics(dong_text, dept):
    _fetch_pool()["jobs"].pop((dong_text, dept), None)


def hours_status(key, sido, sggu):
    """시군구 진료시간(국립중앙의료원). 반환: (DataFrame|None, 'ready'|'loading'|'failed', 메시지)"""
    df = C.cached_hours(sido, sggu)
    if df is not None:
        return df, "ready", ""
    box = _fetch_pool()
    k = ("hours", sido, sggu)
    job = box["jobs"].get(k)
    if job is None:
        job = box["pool"].submit(C.fetch_nmc_hours, key, sido, sggu)
        box["jobs"][k] = job
    if not job.done():
        return None, "loading", ""
    try:
        df, msg = job.result()
    except Exception as e:
        df, msg = pd.DataFrame(), type(e).__name__
    return (df, "ready", "") if len(df) else (None, "failed", msg)


@st.fragment(run_every=2)
def _auto_refresh_when_ready(job_key, text):
    """백그라운드 작업이 끝나면 화면 전체를 다시 그려 실제 데이터로 바꿈."""
    job = _fetch_pool()["jobs"].get(job_key)
    if job is None or job.done():
        st.rerun()
    st.caption(text)


def hbar(df, value, color_field=None):
    """값 크기순으로 정렬된 가로 막대그래프."""
    enc = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(f"{value}:Q", title=None),
        y=alt.Y("변수:N", sort=alt.EncodingSortField(field=value, op="max", order="descending")
                if color_field is None else alt.EncodingSortField(field=value, op="max", order="descending"),
                title=None),
        tooltip=["변수", alt.Tooltip(f"{value}:Q", format=".3f")],
    )
    if color_field:
        enc = enc.encode(color=alt.Color(f"{color_field}:N", title=None,
                         scale=alt.Scale(domain=["판단 강화", "판단 약화"], range=["#C2410C", "#0E8F80"]),
                         legend=None))
    else:
        enc = enc.encode(color=alt.value("#0E8F80"))
    return enc.properties(height=max(160, 30 * len(df) + 30))

# ---------------------------------------------------------------------
# 휴대폰·아이패드 판별
#  - 휴대폰: 브라우저 정보(User-Agent)로 판별
#  - 아이패드: 사파리가 맥처럼 보이므로, 맥 주소(localhost)가 아닌 와이파이 IP로 들어오면 모바일로 봄
#  - 주소 끝에 ?view=pc / ?view=m 을 붙이면 강제로 바꿀 수 있음
#  → 맥(PC) 화면은 그대로, 휴대폰·아이패드에서만 '결론 카드'와 '빠른 증상 버튼'이 보임
# ---------------------------------------------------------------------
import re as _re_m
from urllib.parse import urlparse as _urlparse
try:
    _ua = st.context.headers.get("User-Agent", "")
except Exception:
    _ua = ""
try:
    _host = _urlparse(st.context.url or "").hostname or ""
except Exception:
    _host = ""
DEVICE = C.device_type(_ua)
_view = st.query_params.get("view", "")
MOBILE = (_view == "m") or (_view != "pc" and (DEVICE != "pc" or bool(_re_m.fullmatch(r"\d+\.\d+\.\d+\.\d+", _host))))

QUICK = {"🤢 배 아픔·열": EXAMPLES[0], "🤒 아이 열·기침": EXAMPLES[1], "🤧 목·콧물": EXAMPLES[2],
         "🦵 무릎 통증": EXAMPLES[3], "🩹 두드러기": EXAMPLES[4], "👁 눈 충혈": EXAMPLES[6],
         "🦷 치통": EXAMPLES[7], "🤕 두통·어지럼": EXAMPLES[8]}

if MOBILE:   # 휴대폰에서 누르기 쉬운 크기
    st.markdown("""<style>
      .block-container {padding-top: 1.2rem; padding-left: .8rem; padding-right: .8rem;}
      div[data-testid="stPills"] button {font-size: 15px; padding: 6px 12px;}
      .stButton button, .stDownloadButton button, div[data-testid="stFormSubmitButton"] button {min-height: 46px; font-size: 16px;}
    </style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# 지금 시각에 맞춘 기본 방문일·희망 시간대
#  - 평일 오후 시간대가 끝나는 17시 이후, 토요일 13시 이후에는 다음 진료일로 (야간 진료는 '오늘 저녁'으로 따로 선택)
#  - 일요일·공휴일은 건너뜀
#  - 오늘 가는 경우 희망 시간대는 아직 안 지난 가장 가까운 시간대
# ---------------------------------------------------------------------
_FIXED_HOLIDAYS = {(1, 1), (3, 1), (5, 5), (6, 6), (8, 15), (10, 3), (10, 9), (12, 25)}   # 매년 같은 날 공휴일


def _closed_day(d):
    return d.weekday() == 6 or d in C.KR_HOLIDAYS or (d.month, d.day) in _FIXED_HOLIDAYS


def auto_visit(now=None):
    now = now or dt.datetime.now()
    d, t = now.date(), now.hour * 100 + now.minute
    reason = ""
    if _closed_day(d):
        reason = "closed_day"
    elif t >= 1700 or (d.weekday() == 5 and t >= 1300):     # 오후 시간대(~17시)가 끝나면 다음 진료일
        reason = "after_hours"
    if reason:
        d += dt.timedelta(days=1)
        while _closed_day(d):
            d += dt.timedelta(days=1)
    if d == now.date():
        pref = next((s_ for s_ in range(6) if t < C.SLOT_END[s_]), 1)
    else:
        pref = 1                                   # 다른 날이면 오전(10~12시)
    return d, pref, reason


def day_label(d, today=None):
    today = today or dt.date.today()
    rel = {0: "오늘", 1: "내일", 2: "모레"}.get((d - today).days, "")
    if rel == "오늘" and dt.datetime.now().hour >= 17:
        rel = "오늘 저녁"
    return f"{rel + ' ' if rel else ''}{d:%m/%d}({'월화수목금토일'[d.weekday()]})"


AUTO_DATE, AUTO_PREF, AUTO_REASON = auto_visit()
st.session_state.setdefault("visit_date", AUTO_DATE)
st.session_state.setdefault("pref_slot", AUTO_PREF)
if st.session_state.visit_date < dt.date.today():      # 화면을 켜 둔 채 날짜가 바뀌면 다시 계산
    st.session_state.visit_date, st.session_state.pref_slot = AUTO_DATE, AUTO_PREF

def link_button(label, url, primary=False, same_tab=True):
    style = ("display:block;text-align:center;padding:10px 0;border-radius:10px;text-decoration:none;"
             "font-weight:700;margin:6px 0;" +
             ("background:#0E8F80;color:white;" if primary else "background:white;color:#0B2545;border:1px solid #9FB3C8;"))
    tgt = ' target="_self"' if same_tab else ' target="_blank"'
    return f'<a href="{url}"{tgt} style="{style}">{label}</a>'


def nmap_url(query, appname):
    lk = C.naver_map_links(query, appname)
    return lk["android"] if DEVICE == "android" else (lk["ios"] if DEVICE == "ios" else lk["web_search"])


def emergency_buttons(dong, appname):
    gu = " ".join(C._area_tokens(dong)[1]) or clean_dong(dong)
    st.markdown(link_button("📞 119 전화하기", "tel:119", primary=True)
                + link_button(f"🚑 {gu} 근처 응급실 지도", nmap_url(f"{gu} 응급실", appname))
                + link_button("🌐 응급의료포털 (실시간 응급실 정보)", "https://www.e-gen.or.kr", same_tab=False),
                unsafe_allow_html=True)


def render_tonight(dong, dept, hours_df, appname):
    """🌙 지금 갈 수 있는 곳 — 저녁·휴일이나 문 연 동네 의원이 없을 때 표시."""
    now = dt.datetime.now()
    night, er = C.tonight_places(hours_df, now, dept)
    gu = " ".join(C._area_tokens(dong)[1]) or clean_dong(dong)
    st.markdown(f"#### 🌙 지금 갈 수 있는 곳 <span style='font-size:13px;font-weight:400;color:#64748B'>"
                f"({now:%m/%d %H:%M} 기준 · {_html.escape(gu)})</span>", unsafe_allow_html=True)

    def _night():
        st.markdown("**야간·휴일 진료 의원** — 가벼운 증상이면 여기로")
        if night is not None and not night.empty:
            for r in night.itertuples():
                tel = "".join(ch for ch in r.tel if ch.isdigit())
                state = "🟢 지금 진료 중" if r.open_now else "🟡 곧 진료"
                st.markdown(
                    f"**{_html.escape(r.name)}** · 오늘 {r.hours} · {state}<br>"
                    f"<a href='{nmap_url(r.name + ' ' + gu, appname)}' target='_self'>🗺 지도</a>"
                    + (f" · <a href='tel:{tel}'>📞 {_html.escape(r.tel)}</a>" if tel else ""),
                    unsafe_allow_html=True)
        else:
            st.caption("실제 진료시간 자료(국립중앙의료원)가 아직 없어 지도 검색으로 안내해요. "
                       "가기 전에 전화로 진료 여부를 확인하세요.")
        st.markdown(link_button(f"🔎 {gu} 야간진료 {dept} 찾기", nmap_url(f"{gu} 야간진료 {dept}", appname))
                    + link_button(f"🔎 {gu} 일요일·공휴일 진료 의원 찾기", nmap_url(f"{gu} 휴일진료 의원", appname)),
                    unsafe_allow_html=True)

    def _kids():
        st.markdown("**달빛어린이병원** — 아이가 밤·휴일에 아플 때")
        st.caption("밤늦게·휴일에도 문을 여는 소아 진료 의료기관이에요. 운영 시간은 곳마다 달라서 가기 전에 전화로 확인하세요.")
        st.markdown(link_button(f"🔎 {gu} 달빛어린이병원 찾기", nmap_url(f"{gu} 달빛어린이병원", appname),
                                primary=(dept == "소아청소년과")), unsafe_allow_html=True)

    def _er():
        st.markdown("**응급실 (24시간)** — 응급 증상일 때만")
        st.caption("숨이 차거나, 의식이 흐리거나, 참기 힘든 통증·많은 출혈이 있을 때 이용하세요. "
                   "가벼운 증상으로 응급실을 이용하면 진료비 본인 부담이 커질 수 있어요.")
        if er is not None and not er.empty:
            for r in er.itertuples():
                tel = "".join(ch for ch in r.tel if ch.isdigit())
                st.markdown(f"**{_html.escape(r.name)}** · 응급실 운영<br>"
                            f"<a href='{nmap_url(r.name, appname)}' target='_self'>🗺 지도</a>"
                            + (f" · <a href='tel:{tel}'>📞 {_html.escape(r.tel)}</a>" if tel else ""),
                            unsafe_allow_html=True)
        st.markdown(link_button("📞 119 전화하기", "tel:119")
                    + link_button(f"🔎 {gu} 응급실 찾기", nmap_url(f"{gu} 응급실", appname)),
                    unsafe_allow_html=True)

    parts = [("🏥 야간·휴일 의원", _night), ("🧒 달빛어린이병원", _kids), ("🚑 응급실", _er)]
    if dept == "소아청소년과":                          # 아이 진료면 달빛어린이병원을 먼저
        parts = [parts[1], parts[0], parts[2]]
    if MOBILE:
        for tab, (_, fn) in zip(st.tabs([p[0] for p in parts]), parts):
            with tab:
                fn()
    else:
        for col, (_, fn) in zip(st.columns(3), parts):
            with col.container(border=True):
                fn()


# ---------------------------------------------------------------------
# 헤더
# ---------------------------------------------------------------------
st.markdown(
    """
    <div style="background:#0B2545;padding:18px 24px;border-radius:12px;color:white;margin-bottom:8px">
      <div style="font-size:13px;color:#5EEAD4;font-weight:700">닥터패스 · 증상 기반 진료과·방문 시기 가이드</div>
      <div style="font-size:24px;font-weight:800;margin-top:2px">아플 때, 어느 과로 · 언제 가면 덜 기다릴까</div>
      <div style="font-size:13px;color:#C9D6E3;margin-top:4px">증상 입력 → 진료과 추천 → 문 연 동네 의원과 한산한 시간 → 네이버 지도 · 전화 · 캘린더로 바로 연결</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------
_input_box = st.sidebar if not MOBILE else st.container(border=True)
with _input_box:
    st.session_state.setdefault("symptom", EXAMPLES[0])
    if not MOBILE:
        st.header("입력")

        def _pick_example():
            v = st.session_state.example
            st.session_state.symptom = "" if v == "직접 입력" else v   # '직접 입력'이면 증상칸을 비움

        st.selectbox("예시 문장 불러오기", ["직접 입력"] + EXAMPLES, index=1, key="example", on_change=_pick_example)
    else:
        def _pick_quick():
            v = st.session_state.get("quick")
            if v:
                st.session_state.symptom = QUICK[v]
                st.session_state.quick_go = True        # 버튼 누르면 바로 분석

        st.markdown("**어디가 아프세요?** 버튼을 누르거나 아래에 직접 적어 주세요")
        st.pills("빠른 증상", list(QUICK), key="quick", on_change=_pick_quick, label_visibility="collapsed")

        # 언제 갈지: 지금 갈 수 있는 날부터 3일 (일요일·공휴일 제외)
        _days, _d = [], dt.date.today()
        _now_t = dt.datetime.now().hour * 100 + dt.datetime.now().minute
        if AUTO_DATE == _d or (not _closed_day(_d) and _now_t < 2000):   # 저녁 8시 전이면 '오늘'도 고를 수 있게
            _days.append(_d)
        _d += dt.timedelta(days=1)
        while len(_days) < 3:
            if not _closed_day(_d):
                _days.append(_d)
            _d += dt.timedelta(days=1)
        DAY_OPTS = {day_label(x): x for x in _days}

        def _pick_day():
            v = st.session_state.get("m_day")
            if v:
                st.session_state.visit_date = DAY_OPTS[v]
                if DAY_OPTS[v] == dt.date.today():          # 오늘: 아직 안 지난 가장 가까운 시간대
                    st.session_state.pref_slot = next((s_ for s_ in range(6) if _now_t < C.SLOT_END[s_]), 5)
                else:
                    st.session_state.pref_slot = AUTO_PREF if DAY_OPTS[v] == AUTO_DATE else 1
                st.session_state.quick_go = True

        _cur = day_label(st.session_state.visit_date)
        st.markdown("**언제 가실 건가요?**")
        st.pills("방문일", list(DAY_OPTS), key="m_day", on_change=_pick_day, label_visibility="collapsed",
                 default=_cur if _cur in DAY_OPTS else None)
    # 동네: 입력칸 하나에 '망원'처럼 치면 목록에서 바로 찾아짐. 목록에 없는 동네도 그대로 입력 가능.
    # 분석 버튼을 다시 누르지 않아도 지도 링크에 즉시 반영됨.
    dong = st.selectbox("동네", ALL_DONGS, index=ALL_DONGS.index("서울 강남구 역삼동"),
                        accept_new_options=True, placeholder="예) 망원동, 동탄동")
    if dong and dong not in ALL_DONGS:          # '망원'처럼 일부만 쳐도 목록에 있으면 전체 이름으로
        key = dong.strip().removesuffix("동")
        match = [x for x in ALL_DONGS if key and key in x.split()[-1]]
        if match:
            dong = match[0]
    region, known = region_of(dong)
    st.caption(f"감염병 유행 지표 권역: **{REGION_LABEL[region]}**" + ("" if known else " (지역을 알 수 없어 서울권 기준)"))
    with st.form("input"):
        text = st.text_area("증상", key="symptom",
                            placeholder="증상을 자유롭게 적어 주세요. 예) 어제부터 배가 살살 아프고 열이 나요", height=100)
        _opt = st.expander("📅 방문일 · 희망 시간대 · 복용 약 바꾸기") if MOBILE else st.container()
        with _opt:
            date = st.date_input("방문 예정일", key="visit_date", min_value=dt.date.today())
            pref = st.selectbox("희망 시간대", range(6), format_func=lambda i: C.SLOTS[i], key="pref_slot")
            meds = st.text_input("복용 중인 약 (선택)", placeholder="예) 타이레놀")
        go = st.form_submit_button("분석하기", type="primary", width="stretch")
    if st.session_state.pop("quick_go", False):      # 빠른 증상·방문일 버튼 → 분석까지 한 번에
        go, text = True, st.session_state.symptom
        date, pref = st.session_state.visit_date, st.session_state.pref_slot
    use_real = False
    if HIRA_KEY:
        use_real = st.toggle("실제 의원 사용 (심평원 데이터)", value=True)
    st.caption("※ 진단이 아닌 진료과·방문 시간 안내입니다.\n\n※ 감염병 유행 지표와 혼잡 예측 모델은 공공 통계 구조를 본뜬 시뮬레이션 데이터로 학습했습니다."
               + ("" if HIRA_KEY else "\n\n※ 심평원 인증키가 없어 의원도 시뮬레이션입니다 (README 참고)."))

if go:
    st.session_state.q = dict(text=text, date=date, pref=pref, meds=meds)
elif "q" not in st.session_state:   # 첫 화면부터 시연 예시 결과를 보여 줌
    st.session_state.q = dict(text=EXAMPLES[0], date=AUTO_DATE, pref=AUTO_PREF, meds="")

tab_demo, tab_perf = st.tabs(["진료 안내", "모델 성능"])

# ---------------------------------------------------------------------
# 탭 1: 진료 안내
# ---------------------------------------------------------------------
with tab_demo:
    q = st.session_state.get("q")
    if not q or not q["text"].strip():
        st.info("왼쪽에 증상과 방문 정보를 입력하고 **분석하기**를 눌러 주세요.")
    else:
        emerg = C.check_emergency(q["text"])
        if emerg:
            st.error(
                f"### 응급 증상이 의심됩니다\n감지된 표현: **{', '.join(emerg)}**\n\n"
                "동네 의원 안내 대신 **즉시 119에 연락하거나 가까운 응급실**을 이용하세요."
            )
            emergency_buttons(dong, st.context.url or "http://localhost:8501")
            st.stop()
        ana_level, ana_hits = C.check_anaphylaxis(q["text"])
        if ana_level == "emergency":
            st.error(
                "### 급성 알레르기 반응(아나필락시스)이 의심됩니다\n"
                f"감지된 표현: **{', '.join(dict.fromkeys(ana_hits))}**\n\n"
                "피부 반응과 호흡·순환 증상이 함께 나타나면 빠르게 악화될 수 있습니다. "
                "**즉시 119에 연락하거나 가까운 응급실**로 가세요. "
                "의사에게 처방받은 자가주사기가 있다면 안내받은 대로 사용하세요."
            )
            emergency_buttons(dong, st.context.url or "http://localhost:8501")
            st.stop()
        if ana_level == "caution":
            st.warning(
                f"**알레르기 반응이 의심됩니다** (감지: {', '.join(dict.fromkeys(ana_hits))})\n\n"
                "숨쉬기 힘들어지거나, 목이 조이거나, 입술·혀가 붓거나, 어지러우면 **바로 119**에 연락하세요. "
                "아래 안내는 증상이 가벼운 경우 기준입니다."
            )
        if AUTO_REASON and q["date"] == AUTO_DATE:
            _now = dt.datetime.now()
            why = ("오늘은 일요일·공휴일이라 문 연 동네 의원이 거의 없어요" if AUTO_REASON == "closed_day"
                   else f"지금({_now:%H:%M})은 동네 의원 대부분이 "
                        + ("진료를 마친 시간이에요" if _now.hour >= 18 or _now.weekday() == 5 else "곧 진료를 마치는 시간이에요"))
            where = "위의 ‘언제 가실 건가요?’" if MOBILE else "왼쪽 ‘방문 예정일’"
            extra = " 야간 진료 의원을 찾으려면 ‘오늘 저녁’을 고르세요." if MOBILE and dt.datetime.now().hour < 20 and AUTO_REASON == "after_hours" else ""
            st.info(f"🌙 {why}. **{day_label(AUTO_DATE)}** 기준으로 안내해요. 날짜는 {where}에서 바꿀 수 있어요.{extra}")
        elif q["date"] == dt.date.today():
            st.caption(f"🕒 지금 {dt.datetime.now():%H:%M} 기준 · 이미 지난 시간대는 ‘지난 시간’으로 표시해요.")
        hol_name = C.KR_HOLIDAYS.get(q["date"])
        if hol_name:
            st.info(f"📅 {q['date']:%m/%d}은 **{hol_name}**(공휴일)이라 휴진하는 의원이 많아요. 문 여는 의원만 추천해요.")
        elif q["date"].weekday() == 6:
            st.info("📅 일요일은 대부분의 의원이 휴진해요. 문 여는 의원만 추천해요.")

        # ---- STAGE 1 ----
        top = C.recommend_dept(bundle, q["text"])
        summary_box = st.container() if MOBILE else None     # 휴대폰: 결론 카드를 맨 위에 (아래 계산이 끝나면 채움)
        st.subheader("① 진료과 추천")
        c1, c2, c3 = st.columns([1, 1, 2])
        c1.metric("1순위", top[0][0], f"신뢰도 {top[0][1]*100:.0f}%", delta_color="off")
        c2.metric("2순위", top[1][0], f"신뢰도 {top[1][1]*100:.0f}%", delta_color="off")
        with c3:
            fu = C.follow_up_question(top)
            if fu:
                st.info(f"**추가 확인 질문** — {fu}\n\n신뢰도가 낮아 답변에 따라 추천이 바뀔 수 있어요.")
            else:
                st.success("신뢰도가 충분해 추가 질문 없이 추천합니다.")
            dept = st.radio("혼잡도를 볼 진료과", [top[0][0], top[1][0]], horizontal=True)

        # ---- STAGE 2 ----
        real_df, real_state, real_msg = None, "idle", ""
        if use_real:
            real_df, real_state, real_msg = clinic_status(HIRA_KEY, dong, dept)      # 지금 진료과 먼저
            if real_state == "loading":                                                 # 빠르면 잠깐 기다려 바로 표시
                job = _fetch_pool()["jobs"].get((dong, dept))
                try:
                    job.result(timeout=3)
                except Exception:
                    pass
                real_df, real_state, real_msg = clinic_status(HIRA_KEY, dong, dept)
            for d_ in C.DEPTS:                                                          # 나머지 과도 미리 받기 시작
                if d_ != dept:
                    clinic_status(HIRA_KEY, dong, d_)
        is_real = real_state == "ready"
        if is_real and "scope" in real_df.columns and real_df["scope"].notna().any():
            st.info(f"{C._area_tokens(dong)[0]}에는 {dept} 의원이 없어 **반경 2km**로 넓혀 찾았어요.")
        if real_state == "loading":
            _auto_refresh_when_ready((dong, dept), "⏳ 심평원에서 실제 의원 목록을 받는 중이에요. 준비되면 화면이 자동으로 바뀌어요. (서버가 느리면 최대 1분)")
        if real_state == "failed":
            w1, w2 = st.columns([5, 1])
            w1.warning(f"실제 의원을 불러오지 못해 시뮬레이션 의원으로 보여 줍니다. ({real_msg})")
            if w2.button("다시 시도", key="retry_real"):
                retry_clinics(dong, dept)
                st.rerun()
        hours_note = ""
        h_df = None
        if is_real:
            sido, sggu = C.sido_sggu(real_df["addr"].iloc[0])
            h_df, h_state, h_msg = hours_status(HIRA_KEY, sido, sggu) if sido else (None, "failed", "주소 없음")
            real_df = C.attach_hours(real_df, h_df)
            n_ok = int((real_df["hours_src"] == "nmc").sum())
            if h_state == "ready":
                hours_note = f"진료시간: 국립중앙의료원 자료 ({n_ok}/{len(real_df)}곳 확인, 나머지는 일반 의원 진료시간으로 추정)"
            elif h_state == "loading":
                hours_note = "진료시간: 국립중앙의료원에서 받는 중…"
                _auto_refresh_when_ready(("hours", sido, sggu), "⏳ 국립중앙의료원에서 진료시간(휴무일)을 받는 중이에요. 준비되면 자동으로 바뀌어요.")
            else:
                hours_note = (f"진료시간 자료를 못 받아 일반 의원 진료시간으로 추정했어요 ({h_msg}). "
                              "국립중앙의료원 ‘전국 병·의원 찾기 서비스’를 활용신청하면 실제 진료시간으로 바뀌어요.")
        grid, X, P = C.predict_grid(bundle, dept, region, q["date"], HOLIDAYS_2026,
                                    real=real_df if is_real else None)   # 동네에서 정해진 권역
        # 의원별 최저 혼잡점수 순. 동점이면 원래 순서(실제 의원은 상호에 진료과가 들어간 곳 우선) 유지
        best_clinics = grid.groupby("의원", sort=False).혼잡점수.min().sort_values(kind="stable").index[:6]
        all_closed = (grid["운영"] != "진료").all()
        nexts = []
        if all_closed:                     # 그날 다 쉬면: 가장 빨리 문 여는 의원 순으로 후보를 다시 정렬
            for c_, h_ in grid.attrs.get("hours", {}).items():
                d_, hh_ = C.next_open_day(h_, q["date"])
                if d_:
                    nexts.append((d_, hh_[0], c_, hh_))
            nexts.sort()
            if nexts:
                order = [c_ for *_, c_, _ in nexts] + [c_ for c_ in best_clinics if c_ not in {n[2] for n in nexts}]
                best_clinics = pd.Index(order[:6])
        grid6 = grid[grid.의원.isin(best_clinics)]
        best_i = grid6[grid6.의원 == best_clinics[0]].혼잡점수.idxmin()   # 표 맨 위 의원 = 추천 의원
        best = grid.loc[best_i]

        st.subheader("② 대기 병목 예측")
        pref_rows = grid[(grid.의원 == best.의원) & (grid.slot == q["pref"])]
        if all_closed:
            if (grid["운영"] == "지난 시간").any():
                msg = "**오늘은 남은 진료 시간에 갈 수 있는 후보 의원이 없어요.**"
            else:
                msg = f"**{q['date']:%m/%d}에는 문 여는 후보 의원이 없어요.**"
            if nexts:
                d0, _, c0, h0 = nexts[0]
                msg += f"\n\n가장 가까운 진료일: **{d0:%m/%d}({C.DAY_NAMES[C.day_code(d0)]})** {c0} {C.fmt_hours(h0)}"
            st.warning(msg)
        else:
            msg = (f"**권장 방문: {best.의원} · {C.SLOTS[best.slot]}** — 예측 ‘{best.예측}’ ({best.확률*100:.0f}%)"
                   f"  ·  그날 진료 {best['진료시간']}")
            if not pref_rows.empty:
                pr = pref_rows.iloc[0]
                if pr["운영"] == "진료":
                    msg += f"\n\n희망 시간대({C.SLOT_SHORT[q['pref']]})에 가면: ‘{pr.예측}’ 예상"
                else:
                    msg += f"\n\n희망 시간대({C.SLOT_SHORT[q['pref']]})에는 이 의원이 **{pr['운영']}**이에요."
            st.success(msg)
        if hours_note:
            st.caption(hours_note)
        elif not is_real:
            st.caption("진료시간·휴무: 시뮬레이션 의원이라 일반적인 동네 의원 진료시간으로 가정했어요.")

        SHOW_TONIGHT = bool(AUTO_REASON) or (q["date"] == dt.date.today() and all_closed)
        if SHOW_TONIGHT and not MOBILE:
            render_tonight(dong, dept, h_df, st.context.url or "http://localhost:8501")

        # ---- 후보 의원 표 (각 의원 → 네이버 지도 바로가기) ----
        card = C.symptom_card(q["text"], q["meds"])
        card_txt = "\n".join(f"{k}: {v}" for k, v in card.items())
        try:
            appname = st.context.url or "http://localhost:8501"
        except Exception:
            appname = "http://localhost:8501"
        device = DEVICE
        area = clean_dong(dong)

        info = real_df.set_index("name") if is_real else None

        def clinic_query(clinic):
            # 실제 의원: '상호명 + 시·구'로 검색 → 그 의원의 네이버 플레이스가 바로 열리고 예약 탭에서 예약
            # 시뮬레이션 의원: 실제 상호가 없어 '동네 + 진료과'로 검색
            if is_real and clinic in info.index:
                _, gu = C._area_tokens(dong)
                return f"{clinic} {' '.join(gu)}".strip()
            return f"{area} {dept}".strip()

        pivot = grid6.pivot(index="의원", columns="시간대", values="예측")
        slot_cols = [s_ for s_ in C.SLOT_SHORT if s_ in pivot.columns]
        pivot = pivot.reindex(index=best_clinics, columns=slot_cols).fillna("진료 외")
        if "야간" in pivot and pivot["야간"].isin(["진료 외", "휴무", "지난 시간"]).all():
            pivot = pivot.drop(columns="야간")              # 그날 야간 진료하는 곳이 없으면 열을 숨겨 표를 좁게
            slot_cols = [c_ for c_ in slot_cols if c_ != "야간"]
        day_hours = grid6.drop_duplicates("의원").set_index("의원")["진료시간"]
        pivot.insert(0, f"{q['date']:%m/%d} 진료", [day_hours.get(c, "") for c in pivot.index])
        _hmap, _smap = grid.attrs.get("hours", {}), grid.attrs.get("src", {})
        pivot.insert(0, "운영 상태", [C.open_status(_hmap.get(c, {}), q["date"], estimated=_smap.get(c) == "est")
                                   for c in pivot.index])
        pivot["네이버 지도"] = [C.naver_map_links(clinic_query(c), appname)["web_search"] for c in pivot.index]

        def status_color(v):
            if v.startswith("🟢"):
                return "background-color:#E7F6F2;color:#0B6E63;font-weight:600"
            if v.startswith("🔴"):
                return "background-color:#FDECEC;color:#B42318;font-weight:600"
            return "background-color:#F4F4F5;color:#52525B;font-weight:600"

        def color(v):
            if v == "휴무":
                return "background-color:#E5E7EB;color:#6B7280;font-weight:600"
            if v in ("진료 외", "정보 없음", "지난 시간"):
                return "background-color:#F1F5F9;color:#8BA0B5"
            return f"background-color:{LABEL_COLOR[v]};color:{LABEL_TEXT[v]};font-weight:600"

        left = st.container()
        right = st.container()
        with left:
            st.markdown(f"**{dong} 주변 {dept} 후보 의원 × 시간대** ({REGION_LABEL[region]} 감염병 유행 지표) "
                        f"({q['date']:%m/%d} {'월화수목금토일'[q['date'].weekday()]}요일)")
            st.dataframe(pivot.style.map(color, subset=slot_cols).map(status_color, subset=["운영 상태"]), width="stretch",
                         column_config={"_index": st.column_config.Column("의원", width=170),
                                        **{c_: st.column_config.Column(width=74) for c_ in slot_cols},
                                        f"{q['date']:%m/%d} 진료": st.column_config.Column(width=120),
                                        "운영 상태": st.column_config.Column(width=160),
                                        "네이버 지도": st.column_config.LinkColumn(
                                            "네이버 지도", display_text="지도·예약 ↗", width="small")})
            st.caption("🟢 정상 진료 · 🔴 휴무 · (추정) = 진료시간 자료가 없어 일반 의원 진료시간(평일 9~18시, 토 오전, 일·공휴일 휴무)으로 추정 / "
                       "시간대 칸: 여유~매우혼잡 4단계, 진료 외 = 진료시간이 아닌 시간대, 지난 시간 = 오늘 이미 지난 시간대 / ‘지도·예약 ↗’ → 네이버 지도")

        with right:
            target = pref_rows.index[0] if (not pref_rows.empty and pref_rows.iloc[0]["운영"] == "진료") else best_i
            t = grid.loc[target]
            cls = int(P[target].argmax())
            contrib = C.explain_row(bundle, X.iloc[[target]], cls)
            st.markdown(f"**예측 근거 (SHAP)** — {t.의원} · {t.시간대} → ‘{C.LABELS[cls]}’")
            cdf = pd.DataFrame(contrib, columns=["변수", "기여도"])
            cdf["방향"] = ["판단 강화" if v > 0 else "판단 약화" for v in cdf.기여도]
            st.altair_chart(hbar(cdf, "기여도", color_field="방향"), width="stretch" if MOBILE else 520)
            up = [n for n, v in contrib if v > 0]
            st.caption(f"주황 = ‘{C.LABELS[cls]}’ 판단을 강화 / 청록 = 약화 · 강화 요인: {', '.join(up) if up else '없음'}")

        # ---- 방문할 의원 선택 → 네이버 지도·예약 / 캘린더 ----
        st.markdown("**방문할 의원 선택**")
        best_slot = grid.loc[grid.groupby("의원").혼잡점수.idxmin()].set_index("의원")
        opt = list(best_clinics)
        pick = st.selectbox(
            "방문할 의원", opt, index=opt.index(best.의원), label_visibility="collapsed",
            format_func=lambda c: (f"{c} — 권장 {best_slot.loc[c, '시간대']} ({best_slot.loc[c, '예측']})"
                                   if best_slot.loc[c, "운영"] == "진료"
                                   else (f"{c} — 🔴 이날 휴무" if best_slot.loc[c, "운영"] == "휴무" else f"{c} — 오늘 남은 진료 시간 없음"))
                                  + ("  ★추천" if c == best.의원 and not all_closed else ""))
        pick_row = best_slot.loc[pick]
        visit_date, visit_slot = q["date"], int(pick_row["slot"])
        if pick_row["운영"] != "진료":                              # 그날 쉬면 가장 가까운 진료일로 안내
            nd, nh = C.next_open_day(grid.attrs.get("hours", {}).get(pick, {}), q["date"])
            if nd:
                visit_date = nd
                visit_slot = next((s_ for s_, t_ in enumerate(C.SLOT_TIME) if nh[0] <= t_ < nh[1]), visit_slot)
                st.info(f"{pick}은(는) {q['date']:%m/%d}에 쉬어요. 가장 가까운 진료일은 "
                        f"**{nd:%m/%d}({C.DAY_NAMES[C.day_code(nd)]}) {C.fmt_hours(nh)}**이에요. 캘린더는 이 날짜로 저장돼요.")
        links = C.naver_map_links(clinic_query(pick), appname)
        def _txt(v):                       # 빈 값(NaN·None)은 빈 문자열로
            return "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()

        tel = _txt(info.loc[pick, "tel"]) if is_real and pick in info.index else ""
        addr = _txt(info.loc[pick, "addr"]) if is_real and pick in info.index else ""
        if is_real and (addr or tel):
            st.caption(" · ".join(x for x in [f"📍 {addr}" if addr else "", f"☎ {tel}" if tel else ""] if x))
        # 실데이터 연결 시: C.naver_map_links(실제상호, appname, lat=위도, lng=경도, name=실제상호)

        b1, b2, b3 = st.columns(3)
        if device == "pc":
            map_url, map_label = links["web_search"], "📍 네이버 지도에서 보기·예약"
        else:
            map_url = links["android"] if device == "android" else links["ios"]
            map_label = "📍 네이버 지도 앱으로 열기·예약"
        # target=_self: 새 탭에서 앱 호출이 막히는 브라우저가 있어 같은 탭에서 엶
        b1.markdown(
            f'<a href="{map_url}" target="_self" style="display:block;text-align:center;padding:9px 0;'
            f'border-radius:8px;background:#0E8F80;color:white;text-decoration:none;font-weight:600">{map_label}</a>',
            unsafe_allow_html=True)
        if tel:
            # 네이버 예약이 없는 의원도 많아서 전화 연결을 함께 제공 (휴대폰에서 누르면 바로 전화)
            b2.markdown(
                f'<a href="tel:{"".join(ch for ch in tel if ch.isdigit())}" style="display:block;text-align:center;padding:8px 0;'
                f'border-radius:8px;border:1px solid #C8D3DF;color:#1B2A3A;text-decoration:none">☎ 전화로 예약·문의 ({_html.escape(tel)})</a>',
                unsafe_allow_html=True)
        elif device == "pc":
            b2.caption("앱 연결은 휴대폰에서 이 대시보드를 열면 활성화됩니다.")
        else:
            b2.markdown(
                f'<a href="{links["web_search"]}" target="_self" style="display:block;text-align:center;padding:8px 0;'
                f'border-radius:8px;border:1px solid #C8D3DF;color:#1B2A3A;text-decoration:none">🌐 웹 지도로 열기</a>',
                unsafe_allow_html=True)
        b3.download_button(
            f"⏰ {visit_date:%m/%d} {C.SLOT_SHORT[visit_slot]} 방문 캘린더 저장 (30분 전 알림)",
            C.visit_ics(visit_date, visit_slot, pick, dept, card_txt),
            file_name="닥터패스_방문일정.ics", mime="text/calendar", width="stretch")
        if is_real:
            st.caption(f"지도 검색어: “{clinic_query(pick)}” · 상호명으로 검색해 그 의원의 네이버 플레이스가 열립니다. "
                       "네이버 예약을 쓰는 의원은 ‘예약’ 버튼으로, 아니면 전화로 예약하세요. 예약은 대행하지 않습니다.")
        else:
            st.caption(f"지도 검색어: “{clinic_query(pick)}” · 지금은 시뮬레이션 의원이라 동네+진료과로 검색됩니다. "
                       "심평원 인증키를 넣으면 실제 의원 상호로 바로 연결됩니다.")

        # ---- 휴대폰 결론 카드 ----
        if MOBILE:
            b_name = best.의원
            b_links = C.naver_map_links(clinic_query(b_name), appname)
            b_tel = _txt(info.loc[b_name, "tel"]) if is_real and b_name in info.index else ""
            b_status = C.open_status(_hmap.get(b_name, {}), q["date"], estimated=_smap.get(b_name) == "est")
            if all_closed and nexts:
                d0, _, c0, h0 = nexts[0]
                b_name, when = c0, f"{d0:%m/%d}({C.DAY_NAMES[C.day_code(d0)]}) {C.fmt_hours(h0)}"
                b_links = C.naver_map_links(clinic_query(c0), appname)
                b_tel = _txt(info.loc[c0, "tel"]) if is_real and c0 in info.index else ""
                b_status = ("🔴 오늘 남은 진료 시간이 없어요" if (grid["운영"] == "지난 시간").any()
                            else f"🔴 {q['date']:%m/%d} 휴무") + f" → 다음 진료 {when}"
                when_line = f"🕒 <b>{when}</b>에 방문하세요"
                cal_date, cal_slot = d0, next((s_ for s_, t_ in enumerate(C.SLOT_TIME) if h0[0] <= t_ < h0[1]), 1)
            else:
                when_line = (f"🕒 <b>{q['date']:%m/%d} {C.SLOTS[best.slot]}</b> 방문 권장 · "
                             f"‘{best.예측}’ 예상")
                cal_date, cal_slot = q["date"], int(best.slot)
            m_url = b_links["android"] if DEVICE == "android" else (b_links["ios"] if DEVICE == "ios" else b_links["web_search"])
            btn = ("display:block;text-align:center;padding:12px 0;border-radius:10px;text-decoration:none;"
                   "font-weight:700;font-size:16px;margin-top:8px")
            with summary_box:
                tel_btn = (f'<a href="tel:{"".join(ch for ch in b_tel if ch.isdigit())}" style="{btn};background:white;'
                           f'color:#0B2545;border:1px solid #9FB3C8">📞 전화하기 ({_html.escape(b_tel)})</a>') if b_tel else ""
                card_html = "".join([
                    '<div style="background:#E7F6F2;border:2px solid #0E8F80;border-radius:14px;padding:14px 16px;margin:4px 0 6px">',
                    '<div style="font-size:13px;color:#0B6E63;font-weight:700">한눈에 보는 결론</div>',
                    f'<div style="font-size:22px;font-weight:800;color:#0B2545;margin-top:2px">🩺 {top[0][0]} '
                    f'<span style="font-size:14px;font-weight:500;color:#52606D">(2순위 {top[1][0]})</span></div>',
                    f'<div style="font-size:16px;margin-top:6px">🏥 <b>{_html.escape(b_name)}</b></div>',
                    f'<div style="font-size:14px;color:#334E68;margin-top:2px">{_html.escape(b_status)}</div>',
                    f'<div style="font-size:16px;margin-top:6px">{when_line}</div>',
                    f'<a href="{m_url}" target="_self" style="{btn};background:#0E8F80;color:white">🗺 네이버 지도로 길찾기·예약</a>',
                    tel_btn,
                    '</div>'])
                st.markdown(card_html, unsafe_allow_html=True)
                st.download_button(f"📅 {cal_date:%m/%d} {C.SLOT_SHORT[cal_slot]} 캘린더에 저장 (30분 전 알림)",
                                   C.visit_ics(cal_date, cal_slot, b_name, dept, card_txt),
                                   file_name="닥터패스_방문일정.ics", mime="text/calendar", width="stretch",
                                   key="m_cal")
                if SHOW_TONIGHT:
                    render_tonight(dong, dept, h_df, appname)
                st.caption("자세한 근거와 다른 의원은 아래로 내려 보세요 ↓")

        # ---- ③ 증상 요약 카드 / 이번 주 언제 갈까 ----
        st.subheader("③ 증상 요약 · 방문 일정 · 준비물")
        tab_card, tab_week, tab_prep = st.tabs(["📋 진료 시 보여 줄 증상 요약 카드", "🗓️ 이번 주 언제 갈까",
                                                 f"🎒 {dept} 방문 준비물"])

        with tab_card:
            with st.container(border=True):
                cc = st.columns(4)
                for col, k in zip(cc, ["시작 시점", "주요 증상", "동반 증상", "복용 중인 약"]):
                    col.markdown(f"<div style='font-size:12px;color:#5A6B80'>{k}</div>"
                                 f"<div style='font-size:18px;font-weight:700'>{_html.escape(str(card[k]))}</div>",
                                 unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;color:#44546A;margin-top:6px'>환자 표현: “{_html.escape(card['환자 표현'])}”</div>",
                            unsafe_allow_html=True)
            txt = "\n".join(f"{k}: {v}" for k, v in card.items()) + f"\n추천 진료과: {dept}\n방문 의원: {pick} ({C.SLOTS[int(pick_row['slot'])]})"
            st.download_button("요약 카드 저장 (.txt)", txt, file_name="증상요약카드.txt")

        with tab_week:
            # 고른 의원 한 곳의 방문 예정일부터 7일 × 시간대 혼잡도 (휴무·진료 외·지난 시간 포함)
            week_rows = []
            pick_real = real_df[real_df["name"] == pick] if is_real else None
            for k_ in range(7):
                d_ = q["date"] + dt.timedelta(days=k_)
                g_, _, _ = C.predict_grid(bundle, dept, region, d_, HOLIDAYS_2026,
                                          real=pick_real if is_real else None)
                g_ = g_[g_["의원"] == pick]
                if g_.empty:
                    continue
                for _, r_ in g_.iterrows():
                    week_rows.append({"날짜": d_, "시간대": r_["시간대"], "예측": r_["예측"],
                                      "혼잡점수": r_["혼잡점수"], "운영": r_["운영"], "확률": r_["확률"]})
            wk = pd.DataFrame(week_rows)
            if wk.empty:
                st.info("이 의원의 주간 정보를 만들 수 없어요.")
            else:
                def _day_label(d_):
                    hol_ = C.KR_HOLIDAYS.get(d_)
                    return f"{d_:%m/%d}({'월화수목금토일'[d_.weekday()]})" + (" 공휴일" if hol_ else "")

                wk["날"] = wk["날짜"].map(_day_label)
                order_days = list(dict.fromkeys(wk["날"]))
                heat = wk.pivot(index="날", columns="시간대", values="예측").reindex(
                    index=order_days, columns=[s_ for s_ in C.SLOT_SHORT if s_ in set(wk["시간대"])]).fillna("진료 외")
                if "야간" in heat and heat["야간"].isin(["진료 외", "휴무", "지난 시간"]).all():
                    heat = heat.drop(columns="야간")
                open_ = wk[wk["운영"] == "진료"]
                if len(open_):
                    top = open_.sort_values(["혼잡점수", "날짜"]).head(3)
                    b_ = top.iloc[0]
                    st.success(f"**이번 주 가장 여유로운 때: {_day_label(b_['날짜'])} {b_['시간대']}** — 예측 ‘{b_['예측']}’ "
                               f"({b_['확률']*100:.0f}%)  ·  다른 후보: "
                               + ", ".join(f"{_day_label(r_['날짜'])} {r_['시간대']}({r_['예측']})" for _, r_ in top.iloc[1:].iterrows()))
                else:
                    st.warning("이번 주에는 이 의원의 진료 시간이 없어요. 다른 의원을 골라 보세요.")
                st.markdown(f"**{pick}** · {dept} · 방문 예정일부터 7일")
                st.dataframe(heat.style.map(color), width="stretch",
                             column_config={"_index": st.column_config.Column("날짜", width=130),
                                            **{c_: st.column_config.Column(width=86) for c_ in heat.columns}})
                st.caption("여유 · 보통 · 혼잡 · 매우혼잡 4단계 / 휴무 · 진료 외 · 지난 시간은 회색 / "
                           "예측은 시뮬레이션 데이터로 학습한 모델 기준이에요."
                           + (" 진료시간은 추정값이에요." if (is_real and pick_real is not None and
                                                         (pick_real.get("hours_src", pd.Series([""])) != "nmc").all())
                              or not is_real else ""))

        with tab_prep:
            common_, dept_items_ = C.visit_prep(dept, q["meds"])
            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**공통으로 챙길 것**")
                for i_, it_ in enumerate(common_):
                    st.checkbox(it_, key=f"prep_c_{i_}")
            with p2:
                st.markdown(f"**{dept} 진료라면**")
                for i_, it_ in enumerate(dept_items_):
                    st.checkbox(it_, key=f"prep_d_{dept}_{i_}")
            prep_txt = (f"[{dept} 방문 준비물]\n" + "\n".join(f"- {x}" for x in common_ + dept_items_)
                        + f"\n\n방문 의원: {pick}")
            st.download_button("준비물 목록 저장 (.txt)", prep_txt, file_name=f"{dept}_방문준비물.txt")
            st.caption("일반적인 방문 준비 안내예요. 의원마다 다를 수 있으니 필요하면 방문 전에 전화로 확인하세요.")

# ---------------------------------------------------------------------
# 탭 2: 모델 성능
# ---------------------------------------------------------------------
with tab_perf:
    m = bundle["metrics"]
    a, b, c, d = st.columns(4)
    a.metric("혼잡도 Macro-F1", f"{m['macro_f1']:.3f}")
    b.metric("혼잡도 정확도", f"{m['accuracy']*100:.1f}%")
    c.metric("진료과 Top-1", f"{m['top1']*100:.1f}%")
    d.metric("진료과 Top-2", f"{m['top2']*100:.1f}%")

    l, r = st.columns(2)
    with l:
        st.markdown("**혼동행렬 (행 기준 비율)** — 행: 실제 / 열: 예측")
        cm = pd.DataFrame(m["confusion"], index=C.LABELS, columns=C.LABELS)
        st.dataframe(cm.style.format("{:.0%}").background_gradient(cmap="Greens", vmin=0, vmax=1),
                     width="stretch")
    with r:
        st.markdown("**SHAP 변수 중요도 (평균 |SHAP|)**")
        sg = pd.DataFrame(m["shap_global"], columns=["변수", "중요도"])
        st.altair_chart(hbar(sg, "중요도"), width="stretch")

    st.caption(f"시뮬레이션 데이터 {m['n_rows']:,}건 · 시간순 분할(마지막 8주 테스트) · "
               "진료과 추천은 학습에 없던 증상 표현으로 5-fold 평가 · 시연용 모델은 전체 데이터로 재학습")
