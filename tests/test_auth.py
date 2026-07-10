"""Phase 2 backend auth tests."""

from auth.hashing import hash_password, verify_password


def test_hash_password_is_not_plaintext_and_verifies():
    hashed = hash_password("s3cret-pw")
    assert hashed != "s3cret-pw"
    assert hashed.startswith("$2")  # bcrypt hashes start with $2a/$2b/$2y
    assert verify_password("s3cret-pw", hashed) is True


def test_verify_password_rejects_wrong_password():
    hashed = hash_password("s3cret-pw")
    assert verify_password("wrong", hashed) is False


def test_hash_password_salts_are_unique():
    assert hash_password("same") != hash_password("same")


def test_verify_password_returns_false_on_malformed_hash():
    assert verify_password("anything", "not-a-real-hash") is False
