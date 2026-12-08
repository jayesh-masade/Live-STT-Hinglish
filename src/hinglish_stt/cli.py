"""Command line entry point: `hinglish-stt` opens the web UI, `hinglish-stt FILE` transcribes one file."""
import argparse


def main():
    ap = argparse.ArgumentParser(description="Local Hinglish speech-to-text (Indic-Transcribe Flex)")
    ap.add_argument("file", nargs="?", help="audio or video file to transcribe; omit to launch the web UI")
    args = ap.parse_args()

    if args.file:
        from hinglish_stt.transcribe import transcribe_file

        text, details = transcribe_file(args.file)
        print(text)
        print(f"[{details}]")
    else:
        from hinglish_stt.app import build_ui
        from hinglish_stt.model import get_engine

        get_engine()  # load before the first request so the UI is responsive from the start
        build_ui().launch()


if __name__ == "__main__":
    main()
