"""One module per page; each exposes render()."""
from . import (agent, create, dashboard, evaluations, groundability, intake, library, optimization, playground, reports,
               requirements)

ROUTES = {
    "Dashboard": dashboard.render,
    "Create Agent": create.render,
    "Document Library": library.render,
    "Intake Interview": intake.render,
    "Requirements": requirements.render,
    "Groundability": groundability.render,
    "Agent Configuration": agent.render,
    "Evaluations": evaluations.render,
    "Optimization": optimization.render,
    "Reports": reports.render,
    "Agent Playground": playground.render,
}
