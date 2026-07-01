
from platform import machine


def safeDivid(a, b):
    if b == 0:
        return 0
    else:
        return a / b


# Compute PRF
def getPRF_NoFine(inputs, outputs):
    machine_correct = 0
    for i_in, j_out in zip(inputs, outputs):
        if i_in == j_out and i_in != "O":
            machine_correct += 1
    inputs_new = [ele for ele in inputs if ele != "O"]
    outputs_new = [ele for ele in outputs if ele != "O"]
    human_len = len(inputs_new)
    machine_len = len(outputs_new)

    precision = safeDivid(machine_correct, machine_len)              # Precision
    recall = safeDivid(machine_correct, human_len)                   # Recall
    f1 = safeDivid(2 * precision * recall,  (precision + recall))    # F1 score

    return precision, recall, f1


def getPRF_Fine(inputs, outputs, base):
    # base = ['P', 'L', 'F', 'B']
    machine_correct, human_len, machine_len = {}, {}, {}
    for _each in base:
        machine_correct[_each] = 0
        human_len[_each] = inputs.count("B-" + _each) + inputs.count("S-" + _each)
        machine_len[_each] = outputs.count("B-" + _each) + outputs.count("S-" + _each)

    human_tag_rec = []
    machine_tag_rec = []
    start_temp = 0
    end_temp = 0
    tag_temp = ""
    for i in range(len(inputs)):
        human = inputs[i]
        human_pos = human.split("-")[0]
        human_tag = human.split("-")[-1]
        if human_pos == "S":
            human_tag_rec.append(f"{i}-{i}-{human_tag}")
            end_temp = 0
        if human_pos == "B":
            tag_temp = human_tag
            start_temp = i
        if human_pos == "E":
            end_temp = i
            human_tag_rec.append(f"{start_temp}-{end_temp}-{tag_temp}")


    for i in range(len(outputs)):
        machine = outputs[i]
        machine_pos = machine.split("-")[0]
        machine_tag = machine.split("-")[-1]
        if machine_pos == "S":
            machine_tag_rec.append(f"{i}-{i}-{machine_tag}")
            end_temp = 0
        if machine_pos == "B":
            tag_temp = machine_tag
            start_temp = i
        if machine_pos == "E":
            end_temp = i
            machine_tag_rec.append(f"{start_temp}-{end_temp}-{tag_temp}")


    for ele in human_tag_rec:
        if ele in machine_tag_rec:
            machine_correct[ele.split("-")[-1]] += 1

    # # Three conditions, assuming 1-2 is the gold alignment
    # # 1: The first item must match
    # # 2: There must be no B between 1 and 2
    # # 3: 2 is i
    # # 4: There is no I after 2 and before the next B
    #
    # tag_temp = ""
    # start = 0
    # end = 0
    # for i in range(len(inputs)):
    #     human = inputs[i]
    #     human_pos = human.split("-")[0]
    #     human_tag = human.split("-")[-1]
    #     if human_pos == "B":
    #         # End
    #         if end != 0:
    #             condi1 = inputs[i] == outputs[i]
    #             condi2 = "B" not in [ele[0] for ele in inputs[start:end+1]]
    #             condi3 = outputs[i].split("-")[0] == "I"
    #             after = [ele[0] for ele in inputs[i+1:]]
    #             try:
    #                 condi4 = "I" not in after[:after.index("B")]
    #             except:
    #                 condi4 = "I" not in after
    #             if condi1 and condi2 and condi3 and condi4:
    #                 machine_correct[tag_temp] += 1
    #
    #         # Start a new span
    #         start = i
    #         tag_temp = human_tag
    #     if human_pos == "I":
    #         end = i

    _result = {}
    for _each in base:
        _result[_each] = {}
        _result[_each]["p"] = safeDivid(machine_correct[_each], machine_len[_each])
        _result[_each]["r"] = safeDivid(machine_correct[_each], human_len[_each])
        _result[_each]["f"] = safeDivid(2 * _result[_each]["p"] * _result[_each]["r"], (_result[_each]["p"] + _result[_each]["r"]))

    _result["total"] = {
        "p": safeDivid(sum(list(machine_correct.values())), sum(list(machine_len.values()))),
        "r": safeDivid(sum(list(machine_correct.values())), sum(list(human_len.values())))
    }

    _result["total"]["f"] = safeDivid(2 * _result["total"]["p"] * _result["total"]["r"], (_result["total"]["p"] + _result["total"]["r"]))

    return _result


def getPRF(inputs, outputs, fine=False, basetags=None):
    if fine:
        return getPRF_Fine(inputs, outputs, basetags)
    else:
        return getPRF_NoFine(inputs, outputs)


# Compute PRF from a text file
def getPRF_file(filepath):
    human = []
    machine = []

    lines = open(filepath, 'r', encoding='utf-8').read().strip().splitlines()
    for line in lines:
        temp = line.strip().split("\t")
        human.append(temp[1])
        machine.append(temp[2])

    prf_esult = getPRF(human, machine, True)

    print(prf_esult)
