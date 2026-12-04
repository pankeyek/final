"""
Suggested follow-up actions, written by the team for each topic of the 2024 FEVS questions.

These are RULES, not model output. The model says where a unit differs and how strongly that difference goes with
leaving intention; these notes only say what HR could look into next. They are not proven fixes.
"""

TOPICS = {
    "pay": {
        "label": "Pay",
        "items": {"Q71"},
        "actions": ["Compare pay and grade levels with similar jobs in and outside government.",
                    "Review use of retention incentives and special pay rates for hard-to-keep roles.",
                    "Check exit interviews and stay interviews for mentions of pay."],
    },
    "overall": {
        "label": "Overall satisfaction and attachment",
        "items": {"Q70", "Q72", "Q46", "Q88"},
        "actions": ["Treat this as a broad warning sign: it shows who is unhappy, not why.",
                    "Read the more specific gaps on this page first.",
                    "Hold listening sessions or stay interviews in the unit to find the cause."],
    },
    "growth": {
        "label": "Use of talents and growth",
        "items": {"Q6", "Q1", "Q10", "Q48", "Q25", "Q2", "Q14", "Q13"},
        "actions": ["Review how well assignments match people's skills.",
                    "Check access to training, details and rotations.",
                    "Look at promotion paths: is there a next step inside the unit?"],
    },
    "supervisor": {
        "label": "Immediate supervisor",
        "items": {"Q49", "Q50", "Q51", "Q52", "Q53", "Q54", "Q55", "Q56", "Q61"},
        "actions": ["Look at supervisors' workload and number of direct reports.",
                    "Offer coaching and regular feedback conversations for supervisors.",
                    "Review results by work group with the unit's managers."],
    },
    "leadership": {
        "label": "Senior leadership",
        "items": {"Q57", "Q58", "Q59", "Q60", "Q62", "Q64", "Q65", "Q66", "Q40", "Q68"},
        "actions": ["Share how leaders are responding to this survey.",
                    "Increase leader visibility: town halls, site visits, open Q&A.",
                    "Involve employees in decisions that affect their work."],
    },
    "worklife": {
        "label": "Workload and work-life",
        "items": {"Q5", "Q34", "Q63", "Q36"},
        "actions": ["Review workload and staffing gaps in the unit.",
                    "Check use of flexible schedules and telework options.",
                    "Ask whether leaders visibly support work-life programs."],
    },
    "meaning": {
        "label": "Meaning and mission",
        "items": {"Q86", "Q87", "Q3", "Q89", "Q90", "Q7"},
        "actions": ["Reconnect daily work to the mission in team meetings.",
                    "Recognize contributions that serve the public."],
    },
    "recognition": {
        "label": "Recognition",
        "items": {"Q17", "Q35", "Q69"},
        "actions": ["Review how awards and recognition are used in the unit.",
                    "Check that recognition reaches all groups, not a few."],
    },
    "trust": {
        "label": "Trust that the survey leads to change",
        "items": {"Q47", "Q39"},
        "actions": ["Publish what changed after last year's survey (“you said, we did”).",
                    "Share this year's results with the unit and agree on one or two actions."],
    },
    "fairness": {
        "label": "Fairness and safe reporting",
        "items": {"Q45", "Q8"},
        "actions": ["Review concerns about favoritism and arbitrary action.",
                    "Make sure reporting channels are known and safe to use."],
    },
}

FALLBACK = {"label": "Other workplace experience",
            "actions": ["Discuss this question with the unit in a listening session."]}


def topic_of(item):
    for key, t in TOPICS.items():
        if item in t["items"]:
            return key, t
    return "other", FALLBACK
