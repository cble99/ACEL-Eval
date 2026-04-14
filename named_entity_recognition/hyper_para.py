import json

hypertemp = open("parameters/hyper_para.json", "r", encoding="utf-8").read()
HyperPara = json.loads(hypertemp)


def HyperSave():
    open(HyperPara["pts"] + "/_hyper_para.json", "w", encoding="utf-8").write(json.dumps(HyperPara, indent=4, ensure_ascii=False))
