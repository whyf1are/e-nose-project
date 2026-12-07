# ----------Версия с плавной активацией-----------------------------
import math


#                  Данные
all_inputs = ([800, 100], [150, 700], [400, 400])
all_weights = ([0.01, -0.01], [-0.01, 0.01], [-1, -1])
all_bias = [-3, -3, 825]
targets = ([1, 0, 0], [0, 1, 0], [0, 0, 1])


#                  Функции
def sigmoid(x):  # сигмоидная функция активации
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def neuron(all_inputs, all_weights, all_bias):  # нейрон
    result = [a * b for a, b in zip(all_inputs, all_weights)]
    return sum(result) + all_bias


def activation(x):  # функция активации
    return sigmoid(x)


def layer(all_inputs, all_weights, all_bias):  # слой нейронов
    return [activation(neuron(all_inputs, w, b)) for w, b in zip(all_weights, all_bias)]


def error(outputs, targets):  # функция подсчета ошибок
    result = [(a - b) ** 2 for a, b in zip(outputs, targets)]
    return sum(result)


def total_error(all_weights, all_bias):  # функция подсчета общей ошибки
    all_errors = 0
    for sample, target in zip(all_inputs, targets):
        output = layer(sample, all_weights, all_bias)
        all_errors += error(output, target)
    return all_errors


def slope(all_weights, all_bias, step, index):
    before = total_error(all_weights, all_bias)
    shifted_bias = list(all_bias)
    shifted_bias[index] += step
    after = total_error(all_weights, shifted_bias)
    return (after - before) / step


#                  Вывод

print(f"Общая ошибка: {total_error(all_weights, all_bias):.4f}")
for sample in all_inputs:
    output = layer(sample, all_weights, all_bias)
    print([round(o, 3) for o in output])
for bias in range(700, 901, 5):
    all_errors = total_error(all_weights, [-3, -3, bias])
    print(f"Смещение: {bias}, Общая ошибка: {all_errors:.4f}")
