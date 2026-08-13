import json

hypertemp = open("settings/settings.json", "r", encoding="utf-8").read()
HyperPara = json.loads(hypertemp)


def HyperSave():
    open(HyperPara["checkpoint_dir"] + "/settings.json", "w", encoding="utf-8").write(json.dumps(HyperPara, indent=4, ensure_ascii=False))
