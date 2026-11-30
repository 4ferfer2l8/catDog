# NPC Inteligente com Rede Neural em Unity

> Avaliação prática da disciplina de **Inteligência Artificial**.
> Tema: *Aprendizado de Máquina aplicado à IA de Personagens Não Jogáveis (NPCs)*.

**Jogar online (Play Unity):** [link aqui](https://play.unity.com/en/games/4fd84f8c-06e0-483e-ada6-c7ddeee2df99/webgl-builds)

---

## Sobre a prova

Nesta avaliação, o(a) aluno(a) deverá criar uma cena interativa no UNITY que simule o comportamento adaptativo de um NPC utilizando conceitos de aprendizado de máquina com redes neurais artificiais (RNA).

---

##  Como jogar

| Tecla | Ação |
|---|---|
| **W A S D** ou **setas** | Mover o cachorro |
| **R** ou **Enter** | Reiniciar (o gato **continua sabendo** o que aprendeu) |

---

## Abordagem utilizada

### Por que não usei ML-Agents?

O projeto-base vinha com componentes do **ML-Agents** (`Behavior Parameters`, `Agent`, `Decision Requester`). O ML-Agents usa **aprendizado por reforço**, que exige treinar o modelo fora da Unity com Python e importar um arquivo `.onnx`.

Optei por **implementar a rede neural do zero em C#**, porque:
1. O enunciado pede uma rede que **classifique e preveja o comportamento do player**. Isso é um problema de **aprendizado supervisionado**, não de reforço.
2. O gato **aprende durante o jogo**, na frente do jogador, o que deixa a mudança de comportamento visível.
3. Não há dependência de pacotes externos, então o jogo roda no **WebGL (Play Unity)** sem problemas.
4. Todo o processo (forward, backpropagation, gradiente descendente) fica **visível e explicável** no código.

### Visão geral do ciclo de aprendizado

```mermaid
flowchart LR
    A[Observar a situação<br/>a cada 0,1 s] --> B[Esperar 0,5 s]
    B --> C[Ver para onde o<br/>cachorro realmente foi]
    C --> D[Criar exemplo de treino<br/>entrada + resposta certa]
    D --> E[Treinar a rede<br/>backpropagation]
    E --> F[Prever onde o cachorro<br/>estará em 0,5 s]
    F --> G[Escolher a direção<br/>de fuga mais segura]
    G --> A
```

---

## Estrutura dos scripts

| Script | Objeto na cena | Responsabilidade |
|---|---|---|
| `RedeNeural.cs` | (classe C# pura) | Rede neural MLP: previsão e treinamento |
| `CatIa.cs` | `Env New/Agent` | Coleta de dados, treino, previsão e decisão de fuga do gato |
| `PlayerController.cs` | `Env New/Player` | Movimento do cachorro e detecção do toque no gato |
| `GameController.cs` | `Game Controller` | Vidas, Game Over, reinício, UI e estatísticas |

---

## Explicação com trechos do código

### 1. A Rede Neural (`RedeNeural.cs`)

É um **Perceptron Multicamadas (MLP)** com uma camada oculta:

```
9 entradas  →  16 neurônios ocultos (tanh)  →  2 saídas (linear)
```

**Forward (fazer uma previsão):** cada neurônio soma as entradas multiplicadas pelos pesos e aplica uma função de ativação.

```csharp
// Camada oculta: h = tanh(W1 * x + b1)
for (int h = 0; h < hiddenSize; h++)
{
    float sum = b1[h];
    for (int i = 0; i < inputSize; i++)
        sum += w1[h, i] * input[i];
    hidden[h] = (float)Math.Tanh(sum);
}

// Camada de saída (linear, pois é uma regressão): y = W2 * h + b2
for (int o = 0; o < outputSize; o++)
{
    float sum = b2[o];
    for (int h = 0; h < hiddenSize; h++)
        sum += w2[o, h] * hidden[h];
    output[o] = sum;
}
```

**Treinamento (backpropagation):** compara a previsão com a resposta certa, calcula o erro e ajusta os pesos na direção que diminui esse erro (**gradiente descendente**).

```csharp
// 1) Erro na saída: (previsão - resposta certa)
gradOut[o] = output[o] - target[o];

// 2) Propaga o erro para trás, usando a derivada da tanh: (1 - h²)
gradHidden[h] = soma(w2[o, h] * gradOut[o]) * (1f - hidden[h] * hidden[h]);

// 3) e 4) Ajusta os pesos: peso -= taxaDeAprendizado * gradiente * entrada
w2[o, h] -= learningRate * gradOut[o] * hidden[h];
w1[h, i] -= learningRate * gradHidden[h] * input[i];
```

> Os pesos começam com valores aleatórios pequenos (**inicialização de Xavier**), o que ajuda a rede a convergir.

---

### 2. O que a rede "enxerga": entradas (`CatIA.cs → BuildFeatures`)

Todas as entradas são **normalizadas** (ficam entre aproximadamente -1 e 1), o que é essencial para a rede aprender bem.

| # | Entrada | Por que é útil |
|---|---|---|
| 0, 1 | Posição do gato **relativa** ao cachorro (x, y) | O cachorro tende a ir na direção do gato |
| 2, 3 | Velocidade **atual** do cachorro (x, y) | Para onde ele está indo agora |
| 4, 5 | Velocidade do cachorro **0,2 s atrás** (x, y) | Mostra se ele está fazendo uma curva |
| 6 | **Distância** entre os dois | Perto ou longe muda o comportamento |
| 7, 8 | Posição do cachorro **na arena** (x, y) | Perto da cerca ele é obrigado a virar |

**Saída:** o deslocamento previsto do cachorro nos **próximos 0,5 segundos** (x, y).

---

### 3. Coleta e rotulagem dos dados (`CatIA.cs → CollectSamples`)

Em aprendizado supervisionado, cada exemplo precisa de uma **resposta certa**. Aqui ela só existe **no futuro**, então o gato guarda a situação atual numa fila e espera 0,5 s para ver o que o cachorro realmente fez:

```csharp
// A cada 0,1 s: guarda uma "foto" da situação atual
pending.Enqueue(new Snapshot
{
    time = Time.time,
    features = BuildFeatures(rb.position, player.transform.position,
                             player.Velocity, previousPlayerVelocity),
    playerPos = player.transform.position
});

// 0,5 s depois: já sabemos a resposta certa (para onde ele foi de verdade)
while (pending.Count > 0 && Time.time - pending.Peek().time >= predictionHorizon)
{
    Snapshot s = pending.Dequeue();
    Vector2 realDisplacement = (Vector2)player.transform.position - s.playerPos;
    // ... normaliza e vira um exemplo de treino (entrada + rótulo)
    AddToBuffer(new Sample { input = s.features, target = target });
}
```

Os exemplos ficam num **buffer de até 3000 amostras**. A cada frame, a rede treina com **16 exemplos sorteados** desse buffer (*experience replay*), o que evita que ela "esqueça" padrões antigos.

---

### 4. Como saber se o gato aprendeu (`CatIA.cs → UpdateLearningState`)

Antes de treinar com um exemplo novo, a rede é **testada nele**, um dado que ela nunca viu (**validação**). Esse erro é comparado com o de um "chute burro": supor que o cachorro vai ficar parado.

```csharp
// Quanto a rede é melhor que "chutar que ele fica parado"?
float ratio = valErrorEMA / baselineEMA;   // 1 = inútil, 0 = perfeito
float quality = Mathf.Clamp01((1f - ratio) / (1f - learnedErrorRatio));
float dataAmount = Mathf.Clamp01((float)SamplesCollected / minSamplesToLearn);
Progress = quality * dataAmount;

if (Progress >= 0.999f) State = AIState.Aprendeu;
```

O gato é considerado **"aprendido"** quando:
- o erro da rede está **abaixo de 45%** do erro do chute burro, **e**
- já existem **pelo menos 250 amostras** (cerca de 25 s de jogo).

---

### 5. Do aleatório ao inteligente (`CatIA.cs → Decide`)

A transição é **gradual**. A cada decisão, a chance de o gato usar a rede neural é igual ao seu progresso de aprendizado:

```csharp
// Quanto maior o progresso, maior a chance de usar a rede neural.
usingAIThisDecision = State == AIState.Aprendeu || Random.value < Progress;

if (usingAIThisDecision && distToPlayer < safeDistance)
    FleeUsingPrediction(PredictedPlayerPosition);   // fuga inteligente
else
    Wander();                                       // movimento aleatório
```

| Estado | Progresso | Comportamento |
|---|---|---|
| **Aleatório** | 0% | Anda em direções sorteadas, desviando das paredes |
| **Aprendendo** | 5% a 99% | Mistura aleatório e previsão, cada vez mais previsão |
| **Aprendeu** | 100% | Sempre foge usando a previsão da rede |

---

### 6. A estratégia de fuga (`CatAI.cs → FleeUsingPrediction`)

O gato testa **16 direções** e dá uma nota para cada uma. A grande diferença é que ele foge de **onde o cachorro VAI estar**, não de onde ele está agora:

```csharp
foreach (Vector2 dir in Directions)   // 16 direções
{
    Vector2 future = rb.position + dir * distanciaPossivel;

    // Quanto mais longe do cachorro PREVISTO, melhor
    float score = Vector2.Distance(future, predictedPlayer);

    // Penaliza ir contra a parede
    if (freeDist < lookAhead * 1.5f)
        score -= (lookAhead * 1.5f - freeDist) * 2f;

    // Penaliza ficar perto das bordas (cantos são armadilhas!)
    score -= Mathf.Max(0f, edgeFactor - 0.6f) * 6f;

    // Pequena preferência por não mudar de direção bruscamente
    score += Vector2.Dot(dir, desiredDirection) * 0.3f;

    if (score > bestScore) { bestScore = score; bestDir = dir; }
}
```

---

### 7. Classificação da direção prevista

Além de prever o deslocamento, a saída da rede é **classificada** em uma de 8 direções (ou "parado"). O resultado aparece na UI ("Prevê o cão indo: ...").

```csharp
string[] labels = { "direita", "diagonal dir/cima", "cima", "diagonal esq/cima",
                    "esquerda", "diagonal esq/baixo", "baixo", "diagonal dir/baixo" };
float angle = Mathf.Atan2(v.y, v.x) * Mathf.Rad2Deg;
int idx = Mathf.RoundToInt(angle / 45f) % 8;
```

---

### 8. Colisão e sistema de vidas (`PlayerController.cs` + `GameController.cs`)

```csharp
// PlayerController: detecta o toque no gato
private void OnCollisionEnter2D(Collision2D collision)
{
    CatAI cat = collision.collider.GetComponentInParent<CatAI>();
    if (cat != null) GameController.Instance.OnDogTouchedCat(cat);
}

// GameController: perde vida (com invencibilidade curta para não perder várias de uma vez)
public void OnDogTouchedCat(CatAI touchedCat)
{
    if (IsGameOver || Time.time < invulnerableUntil) return;

    Lives--;
    invulnerableUntil = Time.time + invulnerabilityTime;
    touchedCat.OnCaught();   // gato reaparece longe do cachorro

    if (Lives <= 0) GameOver();
}
```
---

## Resultados observados
 
O jogo mede automaticamente os **toques por minuto** antes e depois do aprendizado:
 
| Fase | Toques por minuto |
|---|---|
| Antes de aprender (aleatório) | 24.2 |
| Depois de aprender (rede neural) | 19 |
| Tempo até aprender | 30 segundos |
 
---

## Principais desafios
 
1. **Rotular os dados:** a "resposta certa" só existe no futuro. A solução foi uma **fila com atraso de 0,5 s**.
2. **Normalização:** sem normalizar entradas e saídas (dividindo pela velocidade máxima e pelo tamanho da arena), a rede não convergia bem.
3. **Definir "aprendeu" de forma objetiva:** usar a **validação contra um modelo de referência** (o chute burro), e não um número fixo arbitrário.
4. **Prever bem não basta:** um gato que só foge em linha reta fica **encurralado nos cantos**. Foi preciso penalizar paredes e bordas.
---

## Tecnologias

- **Unity 6** (2D)
- **C#**
- **TextMeshPro** (interface)
- Rede neural **implementada do zero**, sem bibliotecas externas de Machine Learning
