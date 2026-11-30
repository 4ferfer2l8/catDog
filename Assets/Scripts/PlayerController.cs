using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

[RequireComponent(typeof(Rigidbody2D))]
public class PlayerController : MonoBehaviour
{
    [Header("Movimento")]
    [Tooltip("Velocidade máxima do cachorro (unidades/segundo).")]
    public float moveSpeed = 5f;

    [Tooltip("Quão rápido o cachorro acelera/freia (deixa o movimento fluido).")]
    public float acceleration = 30f;

    public SpriteRenderer spriteRenderer;

    /// <summary>Velocidade atual (lida pelo gato para aprender).</summary>
    public Vector2 Velocity => rb != null ? GetVelocity() : Vector2.zero;

    /// <summary>Quando false, o jogador não consegue mover.</summary>
    [HideInInspector] public bool canMove = true;

    private Rigidbody2D rb;
    private Vector2 input;

    private void Awake()
    {
        rb = GetComponent<Rigidbody2D>();
        rb.gravityScale = 0f;
        rb.freezeRotation = true;
        rb.collisionDetectionMode = CollisionDetectionMode2D.Continuous;
        rb.interpolation = RigidbodyInterpolation2D.Interpolate;

        if (spriteRenderer == null)
            spriteRenderer = GetComponentInChildren<SpriteRenderer>();
    }

    private void Update()
    {
        input = canMove ? ReadInput() : Vector2.zero;

        // Normaliza para que andar na diagonal não seja mais rápido
        if (input.sqrMagnitude > 1f)
            input.Normalize();

        if (spriteRenderer != null && Mathf.Abs(input.x) > 0.01f)
            spriteRenderer.flipX = input.x < 0f;
    }

    private void FixedUpdate()
    {
        // Aproxima a velocidade atual da desejada 
        Vector2 targetVelocity = input * moveSpeed;
        Vector2 newVelocity = Vector2.MoveTowards(GetVelocity(), targetVelocity, acceleration * Time.fixedDeltaTime);
        SetVelocity(newVelocity);
    }

    private Vector2 ReadInput()
    {
        Vector2 dir = Vector2.zero;

#if ENABLE_INPUT_SYSTEM
        Keyboard kb = Keyboard.current;
        if (kb != null)
        {
            if (kb.wKey.isPressed || kb.upArrowKey.isPressed)    dir.y += 1f;
            if (kb.sKey.isPressed || kb.downArrowKey.isPressed)  dir.y -= 1f;
            if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) dir.x += 1f;
            if (kb.aKey.isPressed || kb.leftArrowKey.isPressed)  dir.x -= 1f;
        }
#else
        dir.x = Input.GetAxisRaw("Horizontal");
        dir.y = Input.GetAxisRaw("Vertical");
#endif
        return dir;
    }

    // Detecção de colisão com o gato 
    // Funciona com colliders normais (Collision) ou marcados como "Is Trigger".
    private void OnCollisionEnter2D(Collision2D collision)
    {
        CheckCat(collision.collider);
    }

    private void OnCollisionStay2D(Collision2D collision)
    {
        CheckCat(collision.collider);   // caso continue encostado depois da invencibilidade
    }

    private void OnTriggerEnter2D(Collider2D other)
    {
        CheckCat(other);
    }

    private void CheckCat(Collider2D other)
    {
        CatIA cat = other.GetComponentInParent<CatIA>();
        if (cat != null && GameController.Instance != null)
            GameController.Instance.OnDogTouchedCat(cat);
    }

    public void ResetPlayer(Vector2 position)
    {
        rb.position = position;
        transform.position = position;
        SetVelocity(Vector2.zero);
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
}