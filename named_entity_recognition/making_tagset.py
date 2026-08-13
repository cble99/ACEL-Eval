def making_tagset(_tags, _filepath):
    _tagset = []
    for _tag in _tags:
        if _tag == "O":
            _tagset.append(_tag)
        else:
            _tagset.append("S-" + _tag)
            _tagset.append("B-" + _tag)
            _tagset.append("M-" + _tag)
            _tagset.append("E-" + _tag)

    _fo = open(_filepath, "w", encoding='utf-8')
    _fo.write("\n".join(_tagset))
    _fo.close()
