import os
import google.generativeai as genai


def sanitize_text(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


def load_character_setting(file_path):
    """txt 파일에서 캐릭터 설정집을 읽어옵니다."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        print(f"오류: {file_path} 파일을 찾을 수 없습니다.")
        return None


def run_chatbot():

    setting_text = load_character_setting("./prompts/muchan_lore_prototype_v0.txt")
    if not setting_text:
        return

    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash", system_instruction=setting_text
    )

    chat = model.start_chat(history=[])

    print("=== 캐릭터 롤플레잉 테스트를 시작합니다 (종료: 'exit' 또는 'quit') ===")

    while True:
        user_input = input("나: ")
        user_input = sanitize_text(user_input)

        if user_input.lower() in ["exit", "quit"]:
            print("대화를 종료합니다.")
            break

        try:
            response = chat.send_message(user_input, stream=True)

            print("캐릭터: ", end="")
            for chunk in response:
                if not chunk.text:
                    continue
                print(sanitize_text(chunk.text), end="", flush=True)
            print("\n")

        except Exception as e:

            print(f"\n시스템 에러: {e}")


if __name__ == "__main__":
    run_chatbot()
