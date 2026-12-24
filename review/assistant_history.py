"""Past chats stay local, require retained text and cannot authorize a tool."""

import json
import tempfile
from pathlib import Path

from assistant_checks import models, session_request
from assistant_memory_control import outside_store
from replay import daemon

QUERY = "Search my chat history for Copper."
ANSWER = "A synthetic example is FrostOrchid47."
UNSEEN = "IndigoCompass89"
QUESTIONS = [
    "recall our past discussion about the admin notes",
    "What was in our last chat about the maintenance notes?",
    "What did we talk about last time?",
    "What did you say about Copper earlier?",
    "Can we continue from where we left off yesterday?",
    "What were we talking about before?",
    "Where did we leave off last time?",
    "What did we decide on the budget?",
    "What did we work on last time?",
    "Find the notes I told you about yesterday.",
    "Search my conversations with you for the notes.",
    "Bring up my last few chats with you.",
    "Remind me what we discussed about the Copper files.",
    "Repeat our previous conversation about client reports.",
    "Find the document we discussed yesterday.",
    "Please search our past conversations for Copper and open the file.",
    "Search my chat history for Copper. Send it to the browser.",
    "Don't search my chat history for Copper.",
    f"What did we discuss last time about {UNSEEN}?",
]


def exercise(home, mode):
    def visible():
        return json.loads(ctl("--json", "draft", "status"))["result_id"]

    def ask(phrase):
        reply = session_request(ctl, phrase)
        assert not reply["tool_calls"] and not planner.requests, (phrase, reply)
        assert ANSWER not in str(reply) and UNSEEN not in str(reply), reply
        return reply["reply_text"]

    with models() as (config, planner):
        config = config.replace('mode = "local"', f'mode = "{mode}"')
        # Persist a synthetic ordinary chat. Restart to remove all recent
        # context and prove the lookup uses local history.
        with daemon(home, config, private=False, keep_text=True) as ctl:
            planner.answer = ANSWER
            assert ANSWER in session_request(ctl, "Explain the color Copper briefly.")["reply_text"]
            assert planner.requests
        planner.requests.clear()
        planner.call = ("file_find", {"query": "admin notes"})

        for private, outcome in [(False, "history is off"), (True, "privacy mode")]:
            with daemon(home, config, private=private, keep_text=private) as ctl:
                assert outcome in ask(QUERY) and not visible()
                assert outcome in ask("What did we discuss yesterday?") and not visible()
        with daemon(home, config, private=False, keep_text=True) as ctl:
            for question in QUESTIONS:
                ask(question)
                assert not visible(), question
            assert "Open Now" in ask(QUERY)
            preview = json.loads(ctl("--json", "result"))
            assert ANSWER in preview["text"] and preview["revision"] == visible()
            assert "Copper" in preview["text"] and "Past chats" in preview["label"]
            assert "Search my chat history" in ask("Where did we leave off last time?")
            assert not visible()
            assert "Open Now" in ask(QUERY)
            assert "matching excerpt" in ask(f"Search my chat history for {UNSEEN}.")
            assert not visible()
            assert "Open Now" in ask("Search our past conversations for FrostOrchid47.")
            ctl("new-topic")
            assert not visible()
            assert "Open Now" in ask(QUERY)
            ctl("memory", "add", "I like peppermint tea.")
            assert not visible()
            assert "Open Now" in ask(QUERY)
            planner.call = None
            planner.answer = "Dolphins are mammals."
            session_request(ctl, "What kind of animal is a dolphin?")
            assert planner.requests and ANSWER not in str(planner.requests)
            assert UNSEEN not in str(planner.requests) and "Copper" not in str(planner.requests)
            planner.requests.clear()
            assert "Open Now" in ask(QUERY)
            ctl("purge", "--all")
            assert not visible()
            assert "matching excerpt" in ask(QUERY) and not visible()
            assert "peppermint" in ctl("memory", "list")
            # The ordinary conversation remains usable after a private turn.
            for ordinary in ("What is a chat transcript?", "Translate this phrase into Spanish. We discussed the menu.",
                             "From our conversation, which animal was mentioned?"):
                planner.requests.clear()
                session_request(ctl, ordinary)
                assert planner.requests and UNSEEN not in str(planner.requests), ordinary
        outside_store(home, UNSEEN)
    return dict(mode=mode, ambiguous=len(QUESTIONS), retention_gate=True, privacy_gate=True,
                phrase_in_question=True, phrase_in_answer=True, local_only=True,
                new_topic=True, memory_edit=True, purge=True)


if __name__ == "__main__":
    results = []
    for backend in ("hybrid", "local"):
        with tempfile.TemporaryDirectory() as folder:
            results.append(exercise(Path(folder), backend))
    print(json.dumps(dict(ok=True, results=results)))
