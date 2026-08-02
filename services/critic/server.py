from config import CRITIC_PORT
from services.common.server import build_app, run
from services.critic.card import card
from services.critic.executor import SKILLS

app = build_app(card(), SKILLS)

if __name__ == "__main__":
    run(app, CRITIC_PORT)
