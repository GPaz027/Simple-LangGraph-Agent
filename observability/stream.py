from observability.summaries import summarize_stream_events


def run_turn_stream(app, config: dict, state: dict, print_last_assistant_message) -> None:
    print("\n--- STREAM ---")

    events = []
    for event in app.stream(state, config=config):
        events.append(event)
        print(event)

    snapshot = app.get_state(config)
    final_values = snapshot.values

    print_last_assistant_message(final_values)
    summarize_stream_events(events, final_values)