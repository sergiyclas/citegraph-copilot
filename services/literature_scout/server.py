from config import LITERATURE_SCOUT_PORT
from services.common.server import build_app, run
from services.literature_scout.card import card
from services.literature_scout.executor import SKILLS

app = build_app(card(), SKILLS)

if __name__ == "__main__":
    run(app, LITERATURE_SCOUT_PORT)
