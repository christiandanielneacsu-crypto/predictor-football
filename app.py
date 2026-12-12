"""
Predictor de fútbol - modelo Dixon-Coles
-----------------------------------------
Analiza resultados históricos y calcula probabilidades de cada partido
(1X2, marcador exacto, más/menos 2,5 goles, ambos marcan).

Ejecutar:  streamlit run app.py
Datos:     football-data.co.uk (CSV gratuitos, se descargan solos)
"""

import os
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
LIGAS = {
    "LaLiga (España)": "SP1",
    "Segunda División (España)": "SP2",
    "Premier League (Inglaterra)": "E0",
    "Championship (Inglaterra)": "E1",
    "Serie A (Italia)": "I1",
    "Bundesliga (Alemania)": "D1",
    "Ligue 1 (Francia)": "F1",
    "Eredivisie (Países Bajos)": "N1",
    "Primeira Liga (Portugal)": "P1",
}
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
DATA_DIR = "data"
MAX_GOALS = 10

# "Memoria" del modelo: cuánto pesan los partidos antiguos (decaimiento por día)
MEMORIA = {
    "Corta (forma reciente, ~6 meses)": 0.0040,
    "Media (recomendada, ~1 año)": 0.0019,
    "Larga (~2 años)": 0.0010,
}

# Cuotas para comparar con "el mercado" (solo como referencia de calidad).
# Se prefieren las de cierre, que son las más precisas.
ODDS_SETS = [
    ("PSCH", "PSCD", "PSCA"),
    ("AvgCH", "AvgCD", "AvgCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("PSH", "PSD", "PSA"),
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
]


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start() -> int:
    today = pd.Timestamp.today()
    return today.year if today.month >= 7 else today.year - 1


def parse_csv(path: str, start_year: int):
    df = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, on_bad_lines="skip")
            break
        except UnicodeDecodeError:
            continue
        except Exception:
            return None
    if df is None:
        return None

    need = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    if not set(need).issubset(df.columns):
        return None
    df = df.dropna(subset=need).copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])

    out = df[need].copy()
    out["HomeTeam"] = out["HomeTeam"].astype(str).str.strip()
    out["AwayTeam"] = out["AwayTeam"].astype(str).str.strip()
    out["FTHG"] = out["FTHG"].astype(int)
    out["FTAG"] = out["FTAG"].astype(int)
    out["Season"] = start_year

    # Probabilidades implícitas del mercado (sin margen de la casa)
    mk = pd.DataFrame(np.nan, index=df.index, columns=["MkH", "MkD", "MkA"])
    for cols in ODDS_SETS:
        if all(c in df.columns for c in cols):
            odds = df[list(cols)].apply(pd.to_numeric, errors="coerce")
            inv = 1.0 / odds
            probs = inv.div(inv.sum(axis=1), axis=0)
            probs.columns = ["MkH", "MkD", "MkA"]
            missing = mk["MkH"].isna()
            mk.loc[missing] = probs.loc[missing].values
    out[["MkH", "MkD", "MkA"]] = mk.values
    return out


def download_season(code: str, start_year: int, force: bool = False):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{code}_{season_code(start_year)}.csv")
    is_current = start_year == current_season_start()
    stale = (
        is_current
        and os.path.exists(path)
        and time.time() - os.path.getmtime(path) > 6 * 3600
    )
    if force or not os.path.exists(path) or stale:
        url = BASE_URL.format(season=season_code(start_year), code=code)
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
        except Exception:
            if not os.path.exists(path):
                return None
    return parse_csv(path, start_year)


@st.cache_data(ttl=3600, show_spinner="Descargando datos...")
def load_league(code: str, n_seasons: int, refresh: int = 0) -> pd.DataFrame:
    last = current_season_start()
    frames = []
    for y in range(last - n_seasons + 1, last + 1):
        df = download_season(code, y, force=refresh > 0)
        if df is not None and len(df):
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).sort_values("Date").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Modelo Dixon-Coles
# ----------------------------------------------------------------------------
class DixonColes:
    """
    Goles local    ~ Poisson(exp(ataque_local + defensa_visitante + ventaja_local))
    Goles visitante ~ Poisson(exp(ataque_visitante + defensa_local))
    + corrección rho para marcadores bajos (0-0, 1-0, 0-1, 1-1)
    + los partidos antiguos pesan menos (decaimiento exponencial xi).
    """

    def __init__(self, xi: float = 0.0019):
        self.xi = xi
        self.teams = []
        self.att = {}
        self.dfn = {}
        self.home = 0.25
        self.rho = 0.0
        self.n_matches = 0

    def fit(self, df: pd.DataFrame, ref_date, init=None):
        df = df[df["Date"] < ref_date]
        self.n_matches = len(df)
        teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
        n = len(teams)
        idx = {t: i for i, t in enumerate(teams)}
        hi = df["HomeTeam"].map(idx).values
        ai = df["AwayTeam"].map(idx).values
        x = df["FTHG"].values.astype(float)
        y = df["FTAG"].values.astype(float)
        days = (pd.Timestamp(ref_date) - df["Date"]).dt.days.values
        w = np.exp(-self.xi * days)
        const = gammaln(x + 1) + gammaln(y + 1)
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)

        def nll(p):
            att = p[:n] - p[:n].mean()
            de = p[n : 2 * n]
            home, rho = p[2 * n], p[2 * n + 1]
            lam = np.exp(att[hi] + de[ai] + home)
            mu = np.exp(att[ai] + de[hi])
            ll = x * np.log(lam) - lam + y * np.log(mu) - mu - const
            tau = np.ones_like(lam)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            ll += np.log(np.clip(tau, 1e-10, None))
            return -np.sum(w * ll)

        p0 = np.zeros(2 * n + 2)
        p0[2 * n] = 0.25
        if init is not None:
            for t, i in idx.items():
                p0[i] = init.att.get(t, 0.0)
                p0[n + i] = init.dfn.get(t, 0.0)
            p0[2 * n], p0[2 * n + 1] = init.home, init.rho

        bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-0.2, 0.2)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
        p = res.x
        att = p[:n] - p[:n].mean()
        self.teams = teams
        self.att = {t: att[i] for t, i in idx.items()}
        self.dfn = {t: p[n + i] for t, i in idx.items()}
        self.home, self.rho = p[2 * n], p[2 * n + 1]
        return self

    def _params(self, team):
        """Equipo sin historial (p. ej. recién ascendido): se le asigna el nivel
        medio de los 3 equipos más flojos."""
        if team in self.att:
            return self.att[team], self.dfn[team]
        a = np.mean(sorted(self.att.values())[:3])
        d = np.mean(sorted(self.dfn.values())[-3:])
        return a, d

    def expected_goals(self, home_team, away_team):
        ah, dh = self._params(home_team)
        aa, da = self._params(away_team)
        return np.exp(ah + da + self.home), np.exp(aa + dh)

    def score_matrix(self, home_team, away_team):
        lam, mu = self.expected_goals(home_team, away_team)
        g = np.arange(MAX_GOALS + 1)
        m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        r = self.rho
        m[0, 0] *= 1 - lam * mu * r
        m[0, 1] *= 1 + lam * r
        m[1, 0] *= 1 + mu * r
        m[1, 1] *= 1 - r
        return m / m.sum()

    def predict(self, home_team, away_team):
        m = self.score_matrix(home_team, away_team)
        lam, mu = self.expected_goals(home_team, away_team)
        g = np.arange(MAX_GOALS + 1)
        total = g[:, None] + g[None, :]
        return {
            "H": np.tril(m, -1).sum(),
            "D": np.trace(m),
            "A": np.triu(m, 1).sum(),
            "over25": m[total > 2].sum(),
            "btts": m[1:, 1:].sum(),
            "xg_home": lam,
            "xg_away": mu,
            "matrix": m,
        }


@st.cache_data(show_spinner="Entrenando el modelo...")
def fit_full(df: pd.DataFrame, xi: float) -> DixonColes:
    ref = df["Date"].max() + pd.Timedelta(days=1)
    return DixonColes(xi).fit(df, ref)


# ----------------------------------------------------------------------------
# Backtest (estrictamente temporal: solo se usa el pasado)
# ----------------------------------------------------------------------------
def metrics(P: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1
    return {
        "Log loss ↓": -np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1))),
        "Brier ↓": np.mean(((P - Y) ** 2).sum(axis=1)),
        "Acierto 1X2 ↑": np.mean(P.argmax(axis=1) == y),
    }


@st.cache_data(show_spinner=False)
def backtest(df: pd.DataFrame, test_season: int, xi: float, _progress=None) -> pd.DataFrame:
    test = df[df["Season"] == test_season].sort_values("Date")
    week = (test["Date"] - pd.to_timedelta(test["Date"].dt.weekday, unit="D")).dt.normalize()
    rows, model = [], None
    weeks = sorted(week.unique())
    for k, wk in enumerate(weeks):
        if (df["Date"] < wk).sum() < 150:
            continue
        model = DixonColes(xi).fit(df, wk, init=model)
        for _, r in test[week == wk].iterrows():
            p = model.predict(r["HomeTeam"], r["AwayTeam"])
            rows.append({
                "Fecha": r["Date"].date(),
                "Local": r["HomeTeam"],
                "Visitante": r["AwayTeam"],
                "Resultado": f"{r['FTHG']}-{r['FTAG']}",
                "y": 0 if r["FTHG"] > r["FTAG"] else (1 if r["FTHG"] == r["FTAG"] else 2),
                "pH": p["H"], "pD": p["D"], "pA": p["A"],
                "MkH": r["MkH"], "MkD": r["MkD"], "MkA": r["MkA"],
            })
        if _progress is not None:
            _progress((k + 1) / len(weeks))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Interfaz
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Predictor de fútbol", page_icon="⚽", layout="centered")
st.title("⚽ Predictor de fútbol")
st.caption("Probabilidades con el modelo Dixon-Coles · Datos: football-data.co.uk")

with st.sidebar:
    st.header("Ajustes")
    liga = st.selectbox("Liga", list(LIGAS))
    n_seasons = st.slider("Temporadas de historial", 3, 10, 5)
    memoria = st.selectbox("Memoria del modelo", list(MEMORIA), index=1)
    xi = MEMORIA[memoria]
    if "refresh" not in st.session_state:
        st.session_state.refresh = 0
    if st.button("🔄 Actualizar datos"):
        st.session_state.refresh += 1

data = load_league(LIGAS[liga], n_seasons, st.session_state.refresh)
if data.empty:
    st.error("No se han podido descargar los datos. Comprueba la conexión a internet "
             "y pulsa «Actualizar datos».")
    st.stop()

model = fit_full(data, xi)
last_season = int(data["Season"].max())
current_teams = sorted(
    set(data.loc[data["Season"] == last_season, "HomeTeam"])
    | set(data.loc[data["Season"] == last_season, "AwayTeam"])
)
st.caption(f"{len(data)} partidos cargados · último: {data['Date'].max():%d/%m/%Y}")

tab_pred, tab_fuerzas, tab_bt, tab_info = st.tabs(
    ["🔮 Predicción", "📊 Fuerzas", "🧪 Backtest", "ℹ️ Cómo funciona"]
)

# ---- Predicción -------------------------------------------------------------
with tab_pred:
    c1, c2 = st.columns(2)
    local = c1.selectbox("Local", current_teams, index=0)
    visitante = c2.selectbox("Visitante", current_teams, index=min(1, len(current_teams) - 1))

    if local == visitante:
        st.warning("Elige dos equipos distintos.")
    else:
        p = model.predict(local, visitante)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"1 · {local}", f"{p['H']:.0%}")
        m2.metric("X · Empate", f"{p['D']:.0%}")
        m3.metric(f"2 · {visitante}", f"{p['A']:.0%}")

        m4, m5, m6 = st.columns(3)
        m4.metric("Goles esperados", f"{p['xg_home']:.2f} - {p['xg_away']:.2f}")
        m5.metric("Más de 2,5 goles", f"{p['over25']:.0%}")
        m6.metric("Ambos marcan", f"{p['btts']:.0%}")

        for t in (local, visitante):
            if t not in model.att:
                st.info(f"{t} no tiene historial en los datos cargados: se estima "
                        "con el nivel de los equipos más flojos.")

        st.subheader("Marcadores más probables")
        mat = p["matrix"]
        scores = [(f"{i}-{j}", mat[i, j]) for i in range(7) for j in range(7)]
        top = pd.DataFrame(sorted(scores, key=lambda s: -s[1])[:8],
                           columns=["Marcador", "Probabilidad"])
        top["Probabilidad"] = top["Probabilidad"].map(lambda v: f"{v:.1%}")
        st.dataframe(top, hide_index=True, width="stretch")

        with st.expander("Tabla completa de marcadores (0-5 goles)"):
            grid = pd.DataFrame(mat[:6, :6] * 100,
                                index=[f"{local} {i}" for i in range(6)],
                                columns=[str(j) for j in range(6)])
            st.dataframe(grid.round(1), width="stretch")
            st.caption(f"Filas: goles de {local} · Columnas: goles de {visitante} · en %")

# ---- Fuerzas ----------------------------------------------------------------
with tab_fuerzas:
    st.write("Cuánto marca y encaja cada equipo respecto a la media de la liga "
             "(1,00 = media). Ataque alto es bueno; defensa baja es buena.")
    rows = []
    for t in current_teams:
        a, d = model._params(t)
        rows.append({"Equipo": t, "Ataque": np.exp(a), "Defensa": np.exp(d),
                     "Rating": a - d})
    fz = pd.DataFrame(rows).sort_values("Rating", ascending=False).reset_index(drop=True)
    fz.index += 1
    st.bar_chart(fz.set_index("Equipo")["Rating"], horizontal=True, height=500)
    st.dataframe(fz.round(2), width="stretch")
    st.caption(f"Ventaja de jugar en casa: ×{np.exp(model.home):.2f} goles · "
               f"rho = {model.rho:.3f}")

# ---- Backtest ---------------------------------------------------------------
with tab_bt:
    st.write("Simula una temporada pasada: cada semana el modelo se entrena **solo "
             "con partidos anteriores** y predice los de esa semana. Así se mide "
             "su calidad real, sin hacer trampas con datos del futuro.")
    seasons = sorted(data["Season"].unique())[1:]
    if not seasons:
        st.info("Carga al menos 2 temporadas para hacer backtest.")
    else:
        sel = st.selectbox("Temporada a simular", seasons[::-1],
                           format_func=lambda s: f"{s}/{s + 1}")
        if st.button("▶️ Ejecutar backtest"):
            st.session_state.bt = (sel, xi, LIGAS[liga], n_seasons)

        if st.session_state.get("bt") == (sel, xi, LIGAS[liga], n_seasons):
            bar = st.empty()
            bt = backtest(data, int(sel), xi,
                          _progress=lambda f: bar.progress(f, text="Simulando semana a semana..."))
            bar.empty()
            if bt.empty:
                st.warning("No hay suficientes datos previos para esa temporada.")
            else:
                y = bt["y"].values
                P = bt[["pH", "pD", "pA"]].values
                train = data[data["Season"] < sel]
                base = np.array([
                    (train["FTHG"] > train["FTAG"]).mean(),
                    (train["FTHG"] == train["FTAG"]).mean(),
                    (train["FTHG"] < train["FTAG"]).mean(),
                ])
                res = {"Tu modelo": metrics(P, y),
                       "Base (frecuencias)": metrics(np.tile(base, (len(y), 1)), y)}
                mk_ok = bt[["MkH", "MkD", "MkA"]].notna().all(axis=1).values
                if mk_ok.sum() > 0:
                    res["Mercado (cuotas)*"] = metrics(
                        bt.loc[mk_ok, ["MkH", "MkD", "MkA"]].values, y[mk_ok])
                st.dataframe(pd.DataFrame(res).T.style.format("{:.3f}"),
                             width="stretch")
                st.caption(
                    f"{len(bt)} partidos. ↓ = menos es mejor. Lo importante es batir a la "
                    "base y acercarse al mercado. *Las cuotas de cierre son la referencia "
                    "más dura que existe; se usan solo para medir calidad.")

                st.subheader("Calibración")
                st.caption("Si el modelo dice 40%, ¿pasa ~40% de las veces? "
                           "Cuanto más cerca de la diagonal, mejor.")
                flat_p = P.ravel()
                Y = np.zeros_like(P)
                Y[np.arange(len(y)), y] = 1
                flat_y = Y.ravel()
                bins = np.clip((flat_p * 10).astype(int), 0, 9)
                cal = (pd.DataFrame({"bin": bins, "p": flat_p, "y": flat_y})
                       .groupby("bin").agg(Predicho=("p", "mean"),
                                           Real=("y", "mean"), n=("y", "size")))
                cal = cal[cal["n"] >= 10]
                cal["Ideal"] = cal["Predicho"]
                st.line_chart(cal.set_index("Predicho")[["Real", "Ideal"]])

                with st.expander("Ver todas las predicciones"):
                    show = bt[["Fecha", "Local", "Visitante", "Resultado",
                               "pH", "pD", "pA"]].rename(
                        columns={"pH": "1", "pD": "X", "pA": "2"})
                    st.dataframe(show.style.format({"1": "{:.0%}", "X": "{:.0%}",
                                                    "2": "{:.0%}"}),
                                 hide_index=True, width="stretch")

# ---- Info -------------------------------------------------------------------
with tab_info:
    st.markdown("""
**Modelo.** Cada equipo tiene una fuerza de **ataque** y otra de **defensa**,
más una **ventaja de jugar en casa**. Con ellas se calculan los goles esperados
de cada equipo y, con la distribución de Poisson, la probabilidad de cada
marcador. La corrección de Dixon-Coles ajusta los marcadores bajos (0-0, 1-1…),
que en el fútbol real son más frecuentes de lo que predice un Poisson simple.

**Memoria.** Los partidos recientes pesan más. Con memoria «media», un partido
de hace un año pesa la mitad que uno de esta semana.

**Cómo leer las métricas.**
- *Log loss* y *Brier*: miden si las probabilidades son buenas (menos es mejor).
- *Acierto 1X2*: engaña un poco; en fútbol rara vez pasa de ~50-55%.

**Límites.** No sabe de lesiones, rotaciones, fichajes ni motivación. Es un
punto de partida sólido para mejorar con xG, Elo u otros datos.
""")
