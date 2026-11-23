from pathlib import Path

def qident(value: str) -> str:
    return chr(34) + value.replace(chr(34), chr(34)*2) + chr(34)

def sql_string(value) -> str:
    return chr(39) + str(value).replace(chr(39), chr(39)*2) + chr(39)
