"""Password hashing using bcrypt directly.

passlib is intentionally avoided: passlib 1.7.4 is unmaintained and crashes
reading bcrypt.__about__ under the installed bcrypt 5.x.
"""

import bcrypt


def hash_password(plain: str) -> str:
    hashed = bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False
