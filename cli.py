from langchain_core.messages import HumanMessage

from observability.stream import run_turn_stream
from tests_cli.acceptance import (
    run_math_chain_test,
    run_invalid_input_test,
    run_loop_cap_test,
)
from tests_cli.replay import run_replay_demo


def make_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def print_welcome(thread_id: str) -> None:
    print("=" * 60)
    print("LangGraph CLI Chat")
    print("Author: Gonzalo Paz")
    print(f"Current thread: {thread_id}")
    print("Commands:")
    print("  /new <thread_id>   -> switch to another thread")
    print("  /thread            -> show current thread")
    print("  /state             -> show current persisted state")
    print("  /history           -> show checkpoint history")
    print("  /stream on|off     -> enable or disable streaming mode")
    print("  /help              -> show commands")
    print("  /test_math_chain   -> run acceptance test for the math chain case")
    print("  /test_replay       -> run a replay/resume demo on thread 'demo'")
    print("  /test_invalid_input -> run acceptance test for invalid tool input")
    print("  /test_loop_cap     -> run acceptance test for loop cap / safe exit")
    print("  /exit              -> quit")
    print("=" * 60)


def print_last_assistant_message(result_state: dict) -> None:
    messages = result_state.get("messages", [])
    if not messages:
        print("\nAssistant: [no messages returned]")
        return

    last = messages[-1]
    content = getattr(last, "content", "")
    print(f"\nAssistant: {content}")


def show_state(app, config: dict) -> None:
    snapshot = app.get_state(config)
    print("\n--- CURRENT STATE ---")
    print("Next nodes:", snapshot.next)
    print("Values:")
    print(snapshot.values)


def show_history(app, config: dict) -> None:
    history = list(app.get_state_history(config))
    print(f"\n--- CHECKPOINT HISTORY ({len(history)} checkpoints) ---")
    for idx, checkpoint in enumerate(history, start=1):
        print(f"\nCheckpoint #{idx}")
        print("Config:", checkpoint.config)
        print("Next:", checkpoint.next)
        print("Values keys:", list(checkpoint.values))


def run_turn(app, thread_id: str, user_text: str, stream_mode: bool) -> None:
    config = make_config(thread_id)

    state = {
        "messages": [HumanMessage(content=user_text)],
        "tool_calls": 0,
        "retries": 0,
        "errors": []
    }

    if stream_mode:
        run_turn_stream(
            app,
            config=config,
            state=state,
            print_last_assistant_message=print_last_assistant_message
        )
    else:
        result = app.invoke(state, config=config)
        print_last_assistant_message(result)


def run_cli(app, app_forced) -> None:
    current_thread_id = "session-1"
    stream_mode = False

    print_welcome(current_thread_id)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input == "/exit":
            print("Bye.")
            break

        if user_input == "/help":
            print_welcome(current_thread_id)
            continue

        if user_input == "/thread":
            print(f"Current thread: {current_thread_id}")
            continue

        if user_input.startswith("/new "):
            new_thread = user_input[5:].strip()
            if not new_thread:
                print("Usage: /new <thread_id>")
                continue
            current_thread_id = new_thread
            print(f"Switched to thread: {current_thread_id}")
            continue

        if user_input == "/state":
            show_state(app, make_config(current_thread_id))
            continue

        if user_input == "/history":
            show_history(app, make_config(current_thread_id))
            continue

        if user_input == "/stream on":
            stream_mode = True
            print("Streaming mode enabled.")
            continue

        if user_input == "/stream off":
            stream_mode = False
            print("Streaming mode disabled.")
            continue

        if user_input == "/test_replay":
            run_replay_demo(app, make_config, print_last_assistant_message)
            continue

        if user_input == "/test_math_chain":
            run_math_chain_test(app, make_config, print_last_assistant_message)
            continue

        if user_input == "/test_invalid_input":
            run_invalid_input_test(app_forced, make_config, print_last_assistant_message)
            continue

        if user_input == "/test_loop_cap":
            run_loop_cap_test(app_forced, make_config)
            continue

        run_turn(
            app=app,
            thread_id=current_thread_id,
            user_text=user_input,
            stream_mode=stream_mode,
        )