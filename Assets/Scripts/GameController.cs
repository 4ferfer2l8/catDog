using TMPro;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

public class GameController : MonoBehaviour
{
    public static GameController Instance { get; private set; }

    [Header("Referências da cena")]
    public PlayerController player;    
    public CatIA cat;                  

    [Header("UI")]
    [Tooltip("Texto das vidas (ex.: UI/Text (TMP))")]
    public TMP_Text livesText;
    [Tooltip("Texto com o status da IA (ex.: UI/Text (TMP) (1))")]
    public TMP_Text aiStatusText;
    [Tooltip("Objeto UI/learn — aparece quando o gato aprende")]
    public GameObject learnObject;
    [Tooltip("Objeto UI/GameOver")]
    public GameObject gameOverObject;

    [Header("Regras")]
    public int maxLives = 5;
    [Tooltip("Tempo (s) sem perder vida depois de um toque.")]
    public float invulnerabilityTime = 1.2f;
    [Tooltip("Por quantos segundos o aviso 'aprendeu' fica na tela (0 = sempre).")]
    public float learnPopupDuration = 4f;
    [Tooltip("Se marcado, o gato esquece tudo ao reiniciar. Normalmente deixe desmarcado.")]
    public bool resetBrainOnRestart = false;

    public int Lives { get; private set; }
    public bool IsGameOver { get; private set; }

    // Estatísticas para comparar antes x depois do aprendizado
    private int hitsBefore, hitsAfter;
    private float timeBefore, timeAfter;

    private float invulnerableUntil;
    private bool learnAnnounced;
    private float learnPopupTimer;
    private Vector2 playerStartPos;
    private SpriteRenderer playerSprite;

    private void Awake()
    {
        Instance = this;
    }

    private void Start()
    {
        if (player == null) player = FindAnyObjectByType<PlayerController>();
        if (cat == null) cat = FindAnyObjectByType<CatIA>();

        playerStartPos = player.transform.position;
        playerSprite = player.GetComponentInChildren<SpriteRenderer>();

        if (gameOverObject != null)
        {
            foreach (UnityEngine.UI.Button b in gameOverObject.GetComponentsInChildren<UnityEngine.UI.Button>(true))
            {
                b.onClick.RemoveAllListeners();
                b.onClick.AddListener(Restart);
            }
        }

        StartGame();
    }

    private void StartGame()
    {
        Time.timeScale = 1f;   // garante que o jogo não fique pausado
        Lives = maxLives;
        IsGameOver = false;
        invulnerableUntil = 0f;

        player.canMove = true;
        cat.simulationActive = true;
        player.ResetPlayer(playerStartPos);

        if (gameOverObject != null) gameOverObject.SetActive(false);
        if (learnObject != null) learnObject.SetActive(cat.IsLearned && learnPopupDuration <= 0f);

        UpdateUI();
    }

    private void Update()
    {
        if (!IsGameOver)
        {
            // Mede o tempo jogado em cada fase
            if (cat.IsLearned) timeAfter += Time.deltaTime;
            else timeBefore += Time.deltaTime;

            CheckLearnedFeedback();
        }

        // R ou Enter reinicia a qualquer momento
        if (RestartPressed())
            Restart();

        // Pisca o cachorro enquanto está invencível
        if (playerSprite != null)
            playerSprite.enabled = Time.time >= invulnerableUntil || Mathf.Repeat(Time.time * 10f, 1f) > 0.5f;

        UpdateUI();
    }

    //Chamado pelo PlayerController quando o cachorro encosta no gato
    public void OnDogTouchedCat(CatIA touchedCat)
    {
        if (IsGameOver || Time.time < invulnerableUntil) return;

        Lives--;
        invulnerableUntil = Time.time + invulnerabilityTime;

        if (touchedCat.IsLearned) hitsAfter++;
        else hitsBefore++;

        touchedCat.OnCaught();

        if (Lives <= 0)
            GameOver();
    }

    private void GameOver()
    {
        IsGameOver = true;
        player.canMove = false;
        cat.simulationActive = false;
        if (gameOverObject != null) gameOverObject.SetActive(true);

        Debug.Log($"[GameOver] Antes de aprender: {HitsPerMinute(hitsBefore, timeBefore):0.0} toques/min | " +
                  $"Depois: {HitsPerMinute(hitsAfter, timeAfter):0.0} toques/min");
    }

    public void Restart()
    {
        if (resetBrainOnRestart)
        {
            // Recarrega a cena: o gato volta a não saber nada
            UnityEngine.SceneManagement.SceneManager.LoadScene(
                UnityEngine.SceneManagement.SceneManager.GetActiveScene().buildIndex);
            return;
        }

        // Reinicia SEM apagar o cérebro: o gato continua sabendo o que aprendeu
        StartGame();      // volta o cachorro para o início
        cat.OnCaught();   // coloca o gato num ponto longe dele
    }

    private void CheckLearnedFeedback()
    {
        if (learnObject == null) return;

        if (cat.IsLearned && !learnAnnounced)
        {
            learnAnnounced = true;
            learnPopupTimer = learnPopupDuration;
            learnObject.SetActive(true);
            Debug.Log($"[CatAI] O gato aprendeu! Amostras: {cat.SamplesCollected}, tempo: {Time.timeSinceLevelLoad:0}s");
        }

        if (learnPopupDuration > 0f && learnPopupTimer > 0f)
        {
            learnPopupTimer -= Time.deltaTime;
            if (learnPopupTimer <= 0f) learnObject.SetActive(false);
        }
    }

    private void UpdateUI()
    {
        if (livesText != null)
            livesText.text = $"Vidas: {Lives}";

        if (aiStatusText != null)
        {
            string estado = cat.State switch
            {
                CatIA.AIState.Aleatorio  => "<color=#FFFFFF>Aleatório</color>",
                CatIA.AIState.Aprendendo => "<color=#FFD54A>Aprendendo...</color>",
                _                        => "<color=#5CF2F2>APRENDEU!</color>",
            };

            aiStatusText.text =
                $"Gato: {estado} ({cat.Progress * 100f:0}%)\n" +
                $"Prevê o cão indo: {cat.PredictedDirectionLabel}\n" +
                $"Toques/min: antes {HitsPerMinute(hitsBefore, timeBefore):0.0} | depois {HitsPerMinute(hitsAfter, timeAfter):0.0}";
        }
    }

    private static float HitsPerMinute(int hits, float seconds)
    {
        return seconds < 1f ? 0f : hits / (seconds / 60f);
    }

    private static bool RestartPressed()
    {
#if ENABLE_INPUT_SYSTEM
        Keyboard kb = Keyboard.current;
        return kb != null && (kb.rKey.wasPressedThisFrame || kb.enterKey.wasPressedThisFrame);
#else
        return Input.GetKeyDown(KeyCode.R) || Input.GetKeyDown(KeyCode.Return);
#endif
    }
}