"""Fleet dashboard — Dash + Bootstrap, mounted inside the FastAPI app.

Calls the service layer directly (same process); the REST API stays the
integration surface for external clients.
"""
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from app import model, services

STATUS_COLOR = {"Healthy": "success", "Warning": "warning", "Critical": "danger"}
TREND_SENSORS = ["s4", "s7", "s11", "s12"]  # a representative degradation set
REFRESH_MS = 3000


def _asset_card(a):
    rec = a["recommendation"]
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Strong(a["asset_id"]),
                dbc.Badge(a["status"], color=STATUS_COLOR[a["status"]],
                          className="ms-2"),
            ]),
            html.Div(f"RUL: {a['rul']:.0f} cycles", className="fs-5 mt-1"),
            html.Small(rec["action"], className="text-muted"),
        ]),
        className="mb-2",
        color=STATUS_COLOR[a["status"]], outline=True)


def create_dash_app() -> Dash:
    app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY],
               title="Asset Health Monitor", requests_pathname_prefix="/")

    app.layout = dbc.Container([
        dcc.Interval(id="tick", interval=REFRESH_MS),
        html.H3("Industrial Asset Health Monitoring Platform", className="my-3"),
        html.Div(id="model-banner"),
        dbc.Row([
            dbc.Col([
                html.H5("Fleet — ranked by risk"),
                html.Div(id="fleet-cards"),
                html.H5("Alerts", className="mt-3"),
                html.Div(id="alert-list"),
            ], md=4),
            dbc.Col([
                dcc.Dropdown(id="asset-select", placeholder="Select an asset…"),
                dcc.Graph(id="rul-graph"),
                dcc.Graph(id="sensor-graph"),
            ], md=8),
        ]),
    ], fluid=True)

    @app.callback(
        Output("model-banner", "children"),
        Output("fleet-cards", "children"),
        Output("alert-list", "children"),
        Output("asset-select", "options"),
        Input("tick", "n_intervals"))
    def refresh(_):
        banner = None
        if not model.is_ready():
            banner = dbc.Alert(
                "Model not loaded — run the Kaggle training notebook and place "
                "the artifacts in models/ (see README).", color="warning")
        fleet = services.fleet_overview()
        cards = [_asset_card(a) for a in fleet] or html.Small(
            "Waiting for data…", className="text-muted")
        alerts = [
            dbc.Alert(f"[{al['level']}] {al['message']}",
                      color=STATUS_COLOR.get(al["level"], "secondary"),
                      className="py-1 px-2 mb-1 small")
            for al in services.active_alerts(10)
        ] or html.Small("No alerts yet.", className="text-muted")
        options = [{"label": a["asset_id"], "value": a["asset_id"]} for a in fleet]
        return banner, cards, alerts, options

    @app.callback(
        Output("rul-graph", "figure"),
        Output("sensor-graph", "figure"),
        Input("asset-select", "value"),
        Input("tick", "n_intervals"))
    def detail(asset_id, _):
        empty = go.Figure(layout=dict(template="plotly_white", height=280))
        if not asset_id:
            empty.update_layout(title="Select an asset to see detail")
            return empty, empty

        d = services.asset_detail(asset_id)
        preds, reads = d["predictions"], d["readings"]

        rul_fig = go.Figure(layout=dict(
            template="plotly_white", height=280,
            title=f"{asset_id} — predicted RUL over time",
            yaxis_title="RUL (cycles)", margin=dict(t=40, b=30)))
        rul_fig.add_scatter(x=[p["cycle"] for p in preds],
                            y=[p["rul"] for p in preds], mode="lines")
        rul_fig.add_hline(y=model.WARNING_BELOW, line_dash="dot", line_color="orange")
        rul_fig.add_hline(y=model.CRITICAL_BELOW, line_dash="dot", line_color="red")

        sens_fig = go.Figure(layout=dict(
            template="plotly_white", height=300,
            title="Key sensor trends", margin=dict(t=40, b=30)))
        cycles = [r["cycle"] for r in reads]
        for s in TREND_SENSORS:
            if reads and s in reads[0]:
                sens_fig.add_scatter(x=cycles, y=[r[s] for r in reads],
                                     mode="lines", name=s)
        return rul_fig, sens_fig

    return app
