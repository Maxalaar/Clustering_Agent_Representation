def text_to_dict(text, keyword):
    videos = text.strip().split("\n\n")
    dictionary = {}

    for video in videos:
        if not video.startswith(f"{keyword} "):
            continue

        video_num = video.split(":")[0].replace(f"{keyword}", "").strip()
        description = video.split(":", 1)[1].strip()

        dictionary[video_num] = description

    return dictionary