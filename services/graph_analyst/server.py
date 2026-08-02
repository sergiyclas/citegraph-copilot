from config import GRAPH_ANALYST_PORT
from services.common.server import build_app, run
from services.graph_analyst.card import card
from services.graph_analyst.executor import SKILLS

app = build_app(card(), SKILLS)

if __name__ == "__main__":
    run(app, GRAPH_ANALYST_PORT)
