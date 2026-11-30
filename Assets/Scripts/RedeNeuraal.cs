using System;

/// Treinamento: aprendizado SUPERVISIONADO com Backpropagation + Gradiente Descendente.
[Serializable]
public class RedeNeuraal
{
    public int inputSize;
    public int hiddenSize;
    public int outputSize;

    // Pesos e bias
    public float[,] w1;   // [hidden, input]
    public float[]  b1;   // [hidden]
    public float[,] w2;   // [output, hidden]
    public float[]  b2;   // [output]

    // Buffers reaproveitados 
    private readonly float[] hidden;
    private readonly float[] output;
    private readonly float[] gradOut;
    private readonly float[] gradHidden;

    private readonly Random rng;

    public RedeNeuraal(int inputSize, int hiddenSize, int outputSize, int seed = 42)
    {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;

        rng = new Random(seed);

        w1 = new float[hiddenSize, inputSize];
        b1 = new float[hiddenSize];
        w2 = new float[outputSize, hiddenSize];
        b2 = new float[outputSize];

        hidden = new float[hiddenSize];
        output = new float[outputSize];
        gradOut = new float[outputSize];
        gradHidden = new float[hiddenSize];

        // Inicialização de Xavier: pesos pequenos e aleatórios,
        // proporcionais ao tamanho da camada 
        float limit1 = (float)Math.Sqrt(6.0 / (inputSize + hiddenSize));
        float limit2 = (float)Math.Sqrt(6.0 / (hiddenSize + outputSize));

        for (int h = 0; h < hiddenSize; h++)
            for (int i = 0; i < inputSize; i++)
                w1[h, i] = RandomRange(-limit1, limit1);

        for (int o = 0; o < outputSize; o++)
            for (int h = 0; h < hiddenSize; h++)
                w2[o, h] = RandomRange(-limit2, limit2);
    }

    private float RandomRange(float min, float max)
    {
        return (float)(min + rng.NextDouble() * (max - min));
    }

    /// Propagação para frente (forward): calcula a saída da rede para uma entrada.
    /// Retorna uma CÓPIA da saída.
    public float[] Predict(float[] input)
    {
        Forward(input);
        float[] result = new float[outputSize];
        Array.Copy(output, result, outputSize);
        return result;
    }

    private void Forward(float[] input)
    {
        // Camada oculta: h = tanh(W1 * x + b1)
        for (int h = 0; h < hiddenSize; h++)
        {
            float sum = b1[h];
            for (int i = 0; i < inputSize; i++)
                sum += w1[h, i] * input[i];
            hidden[h] = (float)Math.Tanh(sum);
        }

        // Camada de saída: y = W2 * h + b2
        for (int o = 0; o < outputSize; o++)
        {
            float sum = b2[o];
            for (int h = 0; h < hiddenSize; h++)
                sum += w2[o, h] * hidden[h];
            output[o] = sum;
        }
    }

    /// Treina a rede com UM exemplo (entrada + resposta correta).
    /// Usa o Erro Quadrático Médio (MSE) e Backpropagation.
    /// Retorna o erro desse exemplo ANTES da atualização dos pesos.
    public float Train(float[] input, float[] target, float learningRate)
    {
        Forward(input);

        // 1) Erro na saída: dE/dy = (y - alvo)
        float loss = 0f;
        for (int o = 0; o < outputSize; o++)
        {
            float diff = output[o] - target[o];
            gradOut[o] = diff;
            loss += diff * diff;
        }
        loss /= outputSize;

        // 2) Propaga o erro para a camada oculta: dE/dh * derivada da tanh (1 - h²)
        for (int h = 0; h < hiddenSize; h++)
        {
            float sum = 0f;
            for (int o = 0; o < outputSize; o++)
                sum += w2[o, h] * gradOut[o];
            gradHidden[h] = sum * (1f - hidden[h] * hidden[h]);
        }

        // 3) Atualiza pesos da saída (gradiente descendente)
        for (int o = 0; o < outputSize; o++)
        {
            for (int h = 0; h < hiddenSize; h++)
                w2[o, h] -= learningRate * gradOut[o] * hidden[h];
            b2[o] -= learningRate * gradOut[o];
        }

        // 4) Atualiza pesos da camada oculta
        for (int h = 0; h < hiddenSize; h++)
        {
            for (int i = 0; i < inputSize; i++)
                w1[h, i] -= learningRate * gradHidden[h] * input[i];
            b1[h] -= learningRate * gradHidden[h];
        }

        return loss;
    }

    ///Calcula o erro de um exemplo SEM treinar 
    public float Evaluate(float[] input, float[] target)
    {
        Forward(input);
        float loss = 0f;
        for (int o = 0; o < outputSize; o++)
        {
            float diff = output[o] - target[o];
            loss += diff * diff;
        }
        return loss / outputSize;
    }
}