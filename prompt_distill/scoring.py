import re


class Amazon:
    def clean_response(self, response):
        matches = re.findall(r"<answer>([\s\S]*?)</answer>", response.lower())
        if not matches or not matches[-1].strip():
            return -1
        digits = re.findall(r"\d+", matches[-1])
        return int(digits[0]) if digits else -1
