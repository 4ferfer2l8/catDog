using System.Collections.Generic;
using UnityEngine;

[RequireComponent(typeof(Rigidbody2D))]
public class CatIA : MonoBehaviour
{
    public enum AIState { Aleatorio, Aprendendo, Aprendeu }

    [Header("Referências")]
    public PlayerController player;
    [Tooltip("Objeto que define o tamanho da arena (ex.: Background). Usa os Renderers/Colliders dele.")]
    public Transform arenaBoundsSource;
    [Tooltip("Pai das paredes (objeto 'Walls'). Usado para detectar paredes no caminho.")]
    public Transform wallsRoot;
    [Tooltip("(Opcional) Um sprite pequeno que mostra onde a IA acha que o cachorro vai estar.")]
    public Transform predictionMarker;

    [Header("Movimento do gato")]
    public float moveSpeed = 4.5f;
    public float acceleration = 25f;
    [Tooltip("Velocidade usada enquanto anda aleatoriamente.")]
    public float wanderSpeed = 3f;
    [Tooltip("Se o cachorro estiver mais longe que isso, o gato não precisa fugir.")]
    public float safeDistance = 6f;

    [Header("Aprendizado")]
    [Tooltip("De quanto em quanto tempo uma amostra é registrada (s).")]
    public float sampleInterval = 0.1f;
    [Tooltip("Quanto tempo no futuro a rede tenta prever (s).")]
    public float predictionHorizon = 0.5f;
    public int hiddenNeurons = 16;
    public float learningRate = 0.01f;
    [Tooltip("Exemplos de treino processados por frame.")]
    public int trainStepsPerFrame = 16;
    public int maxBufferSize = 3000;
    [Tooltip("Mínimo de amostras antes de poder ser considerado 'aprendido'.")]
    public int minSamplesToLearn = 250;
    [Tooltip("O gato 'aprendeu' quando o erro da rede fica abaixo desta fração do erro de quem não sabe nada.")]
    [Range(0.1f, 0.9f)] public float learnedErrorRatio = 0.45f;

    [Header("Dados simulados (opcional)")]
    [Tooltip("Pré-treina a rede com dados simulados de um 'perseguidor' antes do jogo começar.")]
    public bool pretrainWithSimulatedData = false;
    public int simulatedSamples = 20000;

    [Header("Feedback visual")]
    public SpriteRenderer spriteRenderer;
    public Color randomColor = Color.white;
    public Color learnedColor = new Color(0.4f, 1f, 1f);

    public AIState State { get; private set; } = AIState.Aleatorio;
    public float Progress { get; private set; }            // 0..1
    public int SamplesCollected { get; private set; }
    public float ValidationError { get; private set; }
    public Vector2 PredictedPlayerPosition { get; private set; }
    public string PredictedDirectionLabel { get; private set; } = "-";
    public bool IsLearned => State == AIState.Aprendeu;
    [HideInInspector] public bool simulationActive = true;

    private const int InputSize = 9;
    private const int OutputSize = 2;

    private RedeNeuraal brain;
    private Rigidbody2D rb;
    private Bounds arena;

    private struct Snapshot
    {
        public float time;
        public float[] features;
        public Vector2 playerPos;
    }

    private struct Sample
    {
        public float[] input;
        public float[] target;
    }

    private readonly Queue<Snapshot> pending = new Queue<Snapshot>();
    private readonly List<Sample> buffer = new List<Sample>();
    private readonly List<RaycastHit2D> castResults = new List<RaycastHit2D>();

    private float sampleTimer;
    private Vector2 previousPlayerVelocity;
    private float prevVelTimer;

    private float valErrorEMA = -1f;     // erro da rede em dados NUNCA vistos
    private float baselineEMA = -1f;     // erro de quem chuta "o cachorro vai ficar parado"

    private Vector2 desiredDirection;
    private float desiredSpeed;
    private float wanderTimer;
    private float decisionTimer;
    private bool usingAIThisDecision;

    private static readonly Vector2[] Directions = BuildDirections(16);

    // =====================================================================

    private void Awake()
    {
        rb = GetComponent<Rigidbody2D>();
        rb.gravityScale = 0f;
        rb.freezeRotation = true;
        rb.collisionDetectionMode = CollisionDetectionMode2D.Continuous;
        rb.interpolation = RigidbodyInterpolation2D.Interpolate;

        if (spriteRenderer == null)
            spriteRenderer = GetComponentInChildren<SpriteRenderer>();

        brain = new RedeNeuraal(InputSize, hiddenNeurons, OutputSize, Random.Range(0, 100000));
    }

    private void Start()
    {
        if (player == null)
            player = FindAnyObjectByType<PlayerController>();

        arena = ComputeArenaBounds();

        if (pretrainWithSimulatedData)
            PretrainWithSimulatedData();

        PickRandomDirection();
    }

    private void Update()
    {
        if (player == null || !simulationActive) return;

        CollectSamples();
        TrainStep();
        UpdateLearningState();
        UpdateVisualFeedback();
    }

    private void FixedUpdate()
    {
        if (player == null || !simulationActive)
        {
            SetVelocity(Vector2.zero);
            return;
        }

        Decide();

        Vector2 targetVel = desiredDirection * desiredSpeed;
        SetVelocity(Vector2.MoveTowards(GetVelocity(), targetVel, acceleration * Time.fixedDeltaTime));
    }

    // 1) COLETA DE DADOS

    private void CollectSamples()
    {
        // Guarda a velocidade do cachorro de ~0,2 s atrás 
        prevVelTimer += Time.deltaTime;
        if (prevVelTimer >= 0.2f)
        {
            prevVelTimer = 0f;
            previousPlayerVelocity = player.Velocity;
        }

        sampleTimer += Time.deltaTime;
        if (sampleTimer >= sampleInterval)
        {
            sampleTimer = 0f;
            pending.Enqueue(new Snapshot
            {
                time = Time.time,
                features = BuildFeatures(rb.position, player.transform.position, player.Velocity, previousPlayerVelocity),
                playerPos = player.transform.position
            });
        }

        // 2) RÓTULO: quando já se passou o "horizonte", da a resposta certa
        while (pending.Count > 0 && Time.time - pending.Peek().time >= predictionHorizon)
        {
            Snapshot s = pending.Dequeue();
            Vector2 realDisplacement = (Vector2)player.transform.position - s.playerPos;

            // Normaliza: 1 = andou a distância máxima possível naquele tempo
            float maxDist = player.moveSpeed * predictionHorizon;
            float[] target =
            {
                Mathf.Clamp(realDisplacement.x / maxDist, -1.5f, 1.5f),
                Mathf.Clamp(realDisplacement.y / maxDist, -1.5f, 1.5f)
            };

            // VALIDAÇÃO: antes de treinar, mede o erro da rede nesse exemplo inédito
            float err = brain.Evaluate(s.features, target);
            float baseErr = (target[0] * target[0] + target[1] * target[1]) / 2f;
            valErrorEMA  = valErrorEMA  < 0 ? err     : Mathf.Lerp(valErrorEMA, err, 0.02f);
            baselineEMA  = baselineEMA  < 0 ? baseErr : Mathf.Lerp(baselineEMA, baseErr, 0.02f);
            ValidationError = valErrorEMA;

            AddToBuffer(new Sample { input = s.features, target = target });
            SamplesCollected++;
        }
    }

    /// Monta o vetor de entrada da rede (tudo normalizado entre ~-1 e 1):
    /// [0,1] posição do gato relativa ao cachorro
    /// [2,3] velocidade atual do cachorro
    /// [4,5] velocidade do cachorro há ~0,2 s
    /// [6]   distância entre eles
    /// [7,8] posição do cachorro na arena (perto da parede ele precisa virar)
    private float[] BuildFeatures(Vector2 catPos, Vector2 playerPos, Vector2 playerVel, Vector2 prevVel)
    {
        Vector2 half = arena.extents;
        Vector2 rel = catPos - playerPos;
        float diag = arena.size.magnitude;
        float speed = Mathf.Max(0.01f, player.moveSpeed);
        Vector2 pNorm = new Vector2(
            (playerPos.x - arena.center.x) / Mathf.Max(0.01f, half.x),
            (playerPos.y - arena.center.y) / Mathf.Max(0.01f, half.y));

        return new float[]
        {
            rel.x / Mathf.Max(0.01f, half.x),
            rel.y / Mathf.Max(0.01f, half.y),
            playerVel.x / speed,
            playerVel.y / speed,
            prevVel.x / speed,
            prevVel.y / speed,
            rel.magnitude / Mathf.Max(0.01f, diag),
            pNorm.x,
            pNorm.y
        };
    }

    private void AddToBuffer(Sample s)
    {
        if (buffer.Count >= maxBufferSize)
            buffer[Random.Range(0, buffer.Count)] = s;   // substitui um antigo aleatório
        else
            buffer.Add(s);
    }

    // 3) TREINAMENTO (supervisionado, contínuo, com "replay" aleatório)
    private void TrainStep()
    {
        if (buffer.Count < 20) return;

        for (int i = 0; i < trainStepsPerFrame; i++)
        {
            Sample s = buffer[Random.Range(0, buffer.Count)];
            brain.Train(s.input, s.target, learningRate);
        }
    }

    private void UpdateLearningState()
    {
        if (baselineEMA <= 0f || SamplesCollected < 20)
        {
            Progress = 0f;
            State = AIState.Aleatorio;
            return;
        }

        // Quanto a rede é melhor que "chutar que ele fica parado"?
        float ratio = valErrorEMA / Mathf.Max(0.0001f, baselineEMA);   // 1 = inútil, 0 = perfeito
        float quality = Mathf.Clamp01((1f - ratio) / (1f - learnedErrorRatio));
        float dataAmount = Mathf.Clamp01((float)SamplesCollected / minSamplesToLearn);
        Progress = quality * dataAmount;

        // Uma vez aprendido, mantém (com uma pequena margem para não ficar piscando)
        if (State == AIState.Aprendeu)
        {
            if (Progress < 0.7f) State = AIState.Aprendendo;
        }
        else if (Progress >= 0.999f)
        {
            State = AIState.Aprendeu;
        }
        else
        {
            State = Progress > 0.05f ? AIState.Aprendendo : AIState.Aleatorio;
        }
    }

    // 4) DECISÃO DE MOVIMENTO
    private void Decide()
    {
        // Previsão da rede (sempre calculada, para o marcador visual)
        float[] features = BuildFeatures(rb.position, player.transform.position, player.Velocity, previousPlayerVelocity);
        float[] pred = brain.Predict(features);
        Vector2 predictedDisp = new Vector2(pred[0], pred[1]) * (player.moveSpeed * predictionHorizon);
        PredictedPlayerPosition = (Vector2)player.transform.position + predictedDisp;
        PredictedDirectionLabel = DirectionLabel(predictedDisp);

        if (predictionMarker != null)
        {
            predictionMarker.gameObject.SetActive(State != AIState.Aleatorio);
            predictionMarker.position = PredictedPlayerPosition;
        }

        // Toma uma nova decisão a cada 0,1 s
        decisionTimer -= Time.fixedDeltaTime;
        if (decisionTimer <= 0f)
        {
            decisionTimer = 0.1f;
            // Quanto maior o progresso, maior a chance de usar a rede neural.
            usingAIThisDecision = State == AIState.Aprendeu || Random.value < Progress;
        }

        float distToPlayer = Vector2.Distance(rb.position, player.transform.position);

        if (usingAIThisDecision && distToPlayer < safeDistance)
        {
            FleeUsingPrediction(PredictedPlayerPosition);
        }
        else
        {
            Wander();
        }
    }

    /// Testa 16 direções e escolhe a que deixa o gato mais longe da
    /// posição PREVISTA do cachorro, penalizando paredes e cantos.
    private void FleeUsingPrediction(Vector2 predictedPlayer)
    {
        float lookAhead = moveSpeed * predictionHorizon;
        float bestScore = float.NegativeInfinity;
        Vector2 bestDir = desiredDirection;

        foreach (Vector2 dir in Directions)
        {
            float freeDist = FreeDistance(dir, lookAhead * 1.5f);
            Vector2 future = rb.position + dir * Mathf.Min(lookAhead, freeDist);

            // Quanto mais longe do cachorro previsto, melhor
            float score = Vector2.Distance(future, predictedPlayer);

            // Penaliza ir contra a parede
            if (freeDist < lookAhead * 1.5f)
                score -= (lookAhead * 1.5f - freeDist) * 2f;

            // Penaliza ficar perto das bordas 
            Vector2 toCenter = (Vector2)arena.center - future;
            float edgeFactor = Mathf.Max(
                Mathf.Abs(toCenter.x) / Mathf.Max(0.01f, arena.extents.x),
                Mathf.Abs(toCenter.y) / Mathf.Max(0.01f, arena.extents.y));
            score -= Mathf.Max(0f, edgeFactor - 0.6f) * 6f;

            // Pequena preferência por não mudar de direção bruscamente
            score += Vector2.Dot(dir, desiredDirection) * 0.3f;

            if (score > bestScore)
            {
                bestScore = score;
                bestDir = dir;
            }
        }

        desiredDirection = bestDir;
        desiredSpeed = moveSpeed;
    }

    ///Movimento aleatório: muda de direção de tempos em tempos e desvia de paredes.
    private void Wander()
    {
        wanderTimer -= Time.fixedDeltaTime;
        if (wanderTimer <= 0f || FreeDistance(desiredDirection, 1f) < 0.9f)
            PickRandomDirection();

        desiredSpeed = wanderSpeed;
    }

    private void PickRandomDirection()
    {
        wanderTimer = Random.Range(0.8f, 2.2f);
        for (int i = 0; i < 10; i++)
        {
            Vector2 dir = Random.insideUnitCircle.normalized;
            if (dir == Vector2.zero) continue;
            if (FreeDistance(dir, 1.5f) >= 1.4f) { desiredDirection = dir; return; }
        }
        desiredDirection = ((Vector2)arena.center - rb.position).normalized;   // sem saída: vai para o centro
    }

    ///Distância livre até uma parede na direção dada (até maxDist).
    private float FreeDistance(Vector2 dir, float maxDist)
    {
        float radius = 0.3f;
        Collider2D col = GetComponent<Collider2D>();
        if (col != null) radius = Mathf.Min(col.bounds.extents.x, col.bounds.extents.y) * 0.9f;

        ContactFilter2D filter = new ContactFilter2D();
        filter.NoFilter();
        filter.useTriggers = false;

        int count = Physics2D.CircleCast(rb.position, radius, dir, filter, castResults, maxDist);
        float nearest = maxDist;
        for (int i = 0; i < count; i++)
        {
            Collider2D c = castResults[i].collider;
            if (!IsWall(c)) continue;
            if (castResults[i].distance < nearest) nearest = castResults[i].distance;
        }

        Vector2 end = rb.position + dir * nearest;
        if (!arena.Contains(new Vector3(end.x, end.y, arena.center.z)))
        {
            float t = nearest;
            while (t > 0f && !arena.Contains(new Vector3(rb.position.x + dir.x * t, rb.position.y + dir.y * t, arena.center.z)))
                t -= 0.1f;
            nearest = Mathf.Max(0f, t);
        }
        return nearest;
    }

    private bool IsWall(Collider2D c)
    {
        if (c == null) return false;
        if (c.attachedRigidbody == rb) return false;                       
        if (player != null && c.transform.IsChildOf(player.transform)) return false;
        if (wallsRoot != null) return c.transform.IsChildOf(wallsRoot);
        return true;
    }

    // 5) FEEDBACK VISUAL
    private void UpdateVisualFeedback()
    {
        if (spriteRenderer == null) return;
        Color target = State == AIState.Aprendeu
            ? learnedColor
            : Color.Lerp(randomColor, learnedColor, Progress * 0.5f);
        spriteRenderer.color = Color.Lerp(spriteRenderer.color, target, Time.deltaTime * 4f);

        if (Mathf.Abs(GetVelocity().x) > 0.1f)
            spriteRenderer.flipX = GetVelocity().x < 0f;
    }

    // Chamado pelo GameController quando o cachorro encosta no gato
    public void OnCaught()
    {
        // Teleporta o gato para um ponto longe do cachorro
        Vector2 best = arena.center;
        float bestDist = -1f;
        for (int i = 0; i < 30; i++)
        {
            Vector2 p = new Vector2(
                Random.Range(arena.min.x + 1f, arena.max.x - 1f),
                Random.Range(arena.min.y + 1f, arena.max.y - 1f));

            bool blocked = false;
            foreach (Collider2D c in Physics2D.OverlapCircleAll(p, 0.6f))
                if (IsWall(c)) { blocked = true; break; }
            if (blocked) continue;

            float d = Vector2.Distance(p, player.transform.position);
            if (d > bestDist) { bestDist = d; best = p; }
        }

        rb.position = best;
        transform.position = best;
        SetVelocity(Vector2.zero);
        pending.Clear();  
        PickRandomDirection();
    }

    // Pré-treino com dados simulados 
    // Simula um "cachorro" que persegue o gato com um pouco de ruído.
    private void PretrainWithSimulatedData()
    {
        float speed = player.moveSpeed;
        for (int i = 0; i < simulatedSamples; i++)
        {
            Vector2 cat = RandomPointInArena();
            Vector2 dog = RandomPointInArena();

            Vector2 chase = (cat - dog).normalized;
            Vector2 prevVel = (chase + Random.insideUnitCircle * 0.6f).normalized * speed * Random.Range(0.3f, 1f);
            Vector2 vel = Vector2.Lerp(prevVel, chase * speed, 0.6f);
            Vector2 futureVel = Vector2.Lerp(vel, chase * speed, 0.5f);

            float[] input = BuildFeatures(cat, dog, vel, prevVel);
            float[] target = { futureVel.x / speed, futureVel.y / speed };
            brain.Train(input, target, learningRate);
        }
        Debug.Log($"[CatAI] Pré-treino com {simulatedSamples} amostras simuladas concluído.");
    }

    private Vector2 RandomPointInArena()
    {
        return new Vector2(Random.Range(arena.min.x, arena.max.x), Random.Range(arena.min.y, arena.max.y));
    }

    // Utilidades
    private Bounds ComputeArenaBounds()
    {
        if (wallsRoot != null)
        {
            bool has = false;
            Bounds b = new Bounds();
            foreach (Collider2D c in wallsRoot.GetComponentsInChildren<Collider2D>())
            {
                if (!has) { b = c.bounds; has = true; } else b.Encapsulate(c.bounds);
            }
            if (has) return b;
        }

        if (arenaBoundsSource != null)
        {
            bool has = false;
            Bounds b = new Bounds();
            foreach (Collider2D c in arenaBoundsSource.GetComponentsInChildren<Collider2D>())
            {
                if (!has) { b = c.bounds; has = true; } else b.Encapsulate(c.bounds);
            }
            if (!has)
            {
                foreach (Renderer r in arenaBoundsSource.GetComponentsInChildren<Renderer>())
                {
                    if (!has) { b = r.bounds; has = true; } else b.Encapsulate(r.bounds);
                }
            }
            if (has) return b;
        }

        // Fallback: o que a câmera enxerga
        Camera cam = Camera.main;
        if (cam != null && cam.orthographic)
        {
            float h = cam.orthographicSize * 2f;
            return new Bounds(cam.transform.position, new Vector3(h * cam.aspect, h, 100f));
        }
        return new Bounds(Vector3.zero, new Vector3(20f, 12f, 100f));
    }

    private static Vector2[] BuildDirections(int n)
    {
        Vector2[] dirs = new Vector2[n];
        for (int i = 0; i < n; i++)
        {
            float a = i * Mathf.PI * 2f / n;
            dirs[i] = new Vector2(Mathf.Cos(a), Mathf.Sin(a));
        }
        return dirs;
    }

    //"Classifica" a previsão em uma das 8 direções 
    private static string DirectionLabel(Vector2 v)
    {
        if (v.magnitude < 0.3f) return "parado";
        string[] labels = { "direita", "diagonal dir/cima", "cima", "diagonal esq/cima", "esquerda", "diagonal esq/baixo", "baixo", "diagonal dir/baixo" };
        float angle = Mathf.Atan2(v.y, v.x) * Mathf.Rad2Deg;
        if (angle < 0) angle += 360f;
        int idx = Mathf.RoundToInt(angle / 45f) % 8;
        return labels[idx];
    }

    private Vector2 GetVelocity()
    {
#if UNITY_6000_0_OR_NEWER
        return rb.linearVelocity;
#else
        return rb.velocity;
#endif
    }

    private void SetVelocity(Vector2 v)
    {
#if UNITY_6000_0_OR_NEWER
        rb.linearVelocity = v;
#else
        rb.velocity = v;
#endif
    }

    private void OnDrawGizmos()
    {
        if (!Application.isPlaying || player == null) return;
        Gizmos.color = Color.red;
        Gizmos.DrawLine(player.transform.position, PredictedPlayerPosition);
        Gizmos.DrawWireSphere(PredictedPlayerPosition, 0.3f);
        Gizmos.color = Color.cyan;
        Gizmos.DrawLine(transform.position, (Vector2)transform.position + desiredDirection * 1.5f);
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireCube(arena.center, arena.size);
    }
}