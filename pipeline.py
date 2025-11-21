# pipeline.py

from util import predict_emotion, generate_response


def chatbot_pipeline(user_message: str) -> dict:
    # Step 1 → Predict user emotion
    emotion = predict_emotion(user_message)

    # Step 2 → Generate a response based on emotion
    bot_reply = generate_response(user_message, emotion)

    return {
        "user_input": user_message,
        "emotion_detected": emotion,
        "bot_response": bot_reply
    }


if __name__ == "__main__":
    while True:
        msg = input("\nYou: ")
        if msg.lower() in {"exit", "quit"}:
            break

        result = chatbot_pipeline(msg)
        print(f"\n[Emotion: {result['emotion_detected']}]")
        print("Bot:", result["bot_response"])
