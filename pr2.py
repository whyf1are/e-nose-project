#что нам дано
all_inputs = ([800, 100], [150, 700], [400, 400])
all_weights = ([0.01, -0.01], [-0.01, 0.01], [-1, -1])
all_bias = [-3, -3, 825]
targets = ([1, 0, 0], [0, 1, 0], [0, 0, 1])

# функции
def neuron(all_inputs, all_weights, all_bias):
    result = [a * b for a,b in zip(all_inputs, all_weights)]
    return sum(result) + all_bias
def activation(x):
    if x > 0:
        return 1
    else:
        return 0
def layer(all_inputs, all_weights, all_bias):
    return [activation(neuron(all_inputs, w, b)) for w, b in zip(all_weights, all_bias)]
def error(outputs, targets):
    result = [a == b for a,b in zip(outputs, targets)]
    return result.count(False)
all_errors = 0
for sample, target in zip(all_inputs, targets):
    output = layer(sample, all_weights, all_bias)
    all_errors += error(output, target)
print(all_errors)

# вывод значений функций при данных нам значениях
for sample in all_inputs:
    print(layer(sample, all_weights, all_bias))