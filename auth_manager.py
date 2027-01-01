import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import json
import hashlib
import datetime
import streamlit as st

# ─────────────────────────────────────────
# STORAGE CONFIG
# ─────────────────────────────────────────
AUTH_DIR  = "./auth_data"
AUTH_FILE = os.path.join(AUTH_DIR, "users.json")
os.makedirs(AUTH_DIR, exist_ok=True)


# ─────────────────────────────────────────
# PASSWORD HASHING — SHA-256
# ─────────────────────────────────────────
def hash_password(password: str) -> str:
    """Return SHA-256 hex digest of the password."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def verify_password(password: str, hashed: str) -> bool:
    """Compare a plain password against a stored hash."""
    return hash_password(password) == hashed


# ─────────────────────────────────────────
# USER DATABASE — JSON FILE
# ─────────────────────────────────────────
def _load_users() -> dict:
    """Load all users from JSON file. Returns {} on error."""
    try:
        if os.path.exists(AUTH_FILE):
            with open(AUTH_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"⚠️ _load_users error: {e}")
    return {}


def _save_users(users: dict) -> bool:
    """Save users dict to JSON file. Returns True on success."""
    try:
        with open(AUTH_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"⚠️ _save_users error: {e}")
        return False


# ─────────────────────────────────────────
# CORE AUTH FUNCTIONS
# ─────────────────────────────────────────
def register_user(
    username: str,
    password: str,
    full_name: str = "",
    email: str = ""
) -> tuple[bool, str]:
    """
    Register a new user.
    Returns (True, "success message") or (False, "error message").
    """
    username = username.strip().lower()

    if not username:
        return False, "Username cannot be empty."
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if not password:
        return False, "Password cannot be empty."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    users = _load_users()

    if username in users:
        return False, f"Username '{username}' is already taken."

    users[username] = {
        "username":   username,
        "full_name":  full_name.strip(),
        "email":      email.strip(),
        "password":   hash_password(password),
        "created_at": datetime.datetime.now().isoformat(),
        "last_login": None,
    }

    if _save_users(users):
        print(f"✅ Registered user: {username}")
        return True, f"Account created successfully! Welcome, {username}."
    else:
        return False, "Registration failed — could not save user data."


def login_user(username: str, password: str) -> tuple[bool, str]:
    """
    Authenticate a user.
    Returns (True, "welcome message") or (False, "error message").
    Updates last_login on success.
    """
    username = username.strip().lower()

    if not username or not password:
        return False, "Please enter both username and password."

    users = _load_users()

    if username not in users:
        return False, "Username not found. Please register first."

    user = users[username]

    if not verify_password(password, user["password"]):
        return False, "Incorrect password. Please try again."

    # Update last login
    users[username]["last_login"] = datetime.datetime.now().isoformat()
    _save_users(users)

    print(f"✅ Login: {username}")
    return True, f"Welcome back, {user.get('full_name') or username}!"


def get_user_info(username: str) -> dict:
    """Return user info dict for a given username. Returns {} if not found."""
    users = _load_users()
    user = users.get(username.strip().lower(), {})
    # Never return the password hash
    return {k: v for k, v in user.items() if k != "password"}


def delete_user(username: str) -> bool:
    """Delete a user account. Returns True on success."""
    users = _load_users()
    username = username.strip().lower()
    if username in users:
        del users[username]
        return _save_users(users)
    return False


def change_password(
    username: str,
    old_password: str,
    new_password: str
) -> tuple[bool, str]:
    """
    Change a user's password.
    Returns (True, "success") or (False, "error message").
    """
    username = username.strip().lower()
    users = _load_users()

    if username not in users:
        return False, "User not found."
    if not verify_password(old_password, users[username]["password"]):
        return False, "Current password is incorrect."
    if len(new_password) < 6:
        return False, "New password must be at least 6 characters."

    users[username]["password"] = hash_password(new_password)
    if _save_users(users):
        return True, "Password changed successfully."
    return False, "Failed to save new password."


# ─────────────────────────────────────────
# SESSION HELPERS
# ─────────────────────────────────────────
def get_current_user() -> str:
    """Return the currently logged-in username or empty string."""
    return st.session_state.get("username", "")


def is_logged_in() -> bool:
    """Return True if a user is currently logged in."""
    return bool(st.session_state.get("logged_in", False))


def logout():
    """Clear login session state."""
    st.session_state["logged_in"] = False
    st.session_state["username"]  = ""
    print("✅ User logged out")


def _set_login(username: str):
    """Set session state for a successful login."""
    st.session_state["logged_in"] = True
    st.session_state["username"]  = username


# ─────────────────────────────────────────
# LOGIN UI
# ─────────────────────────────────────────
def login_ui():
    """
    Render the login form.
    Sets st.session_state["logged_in"] and st.session_state["username"]
    on successful login.
    """
    st.subheader("🔐 Login to Your Account")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input(
            "Username",
            placeholder="Enter your username",
            key="login_username"
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            key="login_password"
        )
        submit = st.form_submit_button(
            "🔐 Login",
            use_container_width=True
        )

    if submit:
        if not username or not password:
            st.error("❌ Please fill in both fields.")
            return

        success, message = login_user(username, password)

        if success:
            _set_login(username.strip().lower())
            st.success(f"✅ {message}")
            st.rerun()
        else:
            st.error(f"❌ {message}")

    # Hint for demo
    st.divider()
    st.caption("Don't have an account? Use the **Register** tab above.")


# ─────────────────────────────────────────
# REGISTER UI
# ─────────────────────────────────────────
def register_ui():
    """
    Render the registration form.
    Auto-logs in on successful registration.
    """
    st.subheader("📝 Create a New Account")

    with st.form("register_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            full_name = st.text_input(
                "Full Name",
                placeholder="e.g. John Doe",
                key="reg_full_name"
            )
            username = st.text_input(
                "Username *",
                placeholder="min. 3 characters",
                key="reg_username"
            )

        with col2:
            email = st.text_input(
                "Email (optional)",
                placeholder="e.g. john@email.com",
                key="reg_email"
            )
            password = st.text_input(
                "Password *",
                type="password",
                placeholder="min. 6 characters",
                key="reg_password"
            )

        confirm = st.text_input(
            "Confirm Password *",
            type="password",
            placeholder="Re-enter password",
            key="reg_confirm"
        )

        submit = st.form_submit_button(
            "📝 Create Account",
            use_container_width=True
        )

    if submit:
        # Client-side validations
        if not username or not password or not confirm:
            st.error("❌ Username, Password, and Confirm Password are required.")
            return

        if password != confirm:
            st.error("❌ Passwords do not match.")
            return

        if len(password) < 6:
            st.error("❌ Password must be at least 6 characters.")
            return

        if len(username.strip()) < 3:
            st.error("❌ Username must be at least 3 characters.")
            return

        success, message = register_user(
            username=username,
            password=password,
            full_name=full_name,
            email=email
        )

        if success:
            # Auto-login after registration
            _set_login(username.strip().lower())
            st.success(f"✅ {message}")
            st.balloons()
            st.rerun()
        else:
            st.error(f"❌ {message}")

    st.divider()
    st.caption("Already have an account? Use the **Login** tab above.")


# ─────────────────────────────────────────
# PROFILE UI (optional — use in sidebar)
# ─────────────────────────────────────────
def profile_ui():
    """
    Render a minimal profile panel.
    Shows user info and a change-password form.
    """
    username = get_current_user()
    if not username:
        st.warning("Not logged in.")
        return

    info = get_user_info(username)

    st.subheader("👤 My Profile")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Username:** {info.get('username', 'N/A')}")
        st.markdown(f"**Full Name:** {info.get('full_name', 'N/A') or 'N/A'}")
    with col2:
        st.markdown(f"**Email:** {info.get('email', 'N/A') or 'N/A'}")
        last = info.get("last_login", "N/A")
        if last and last != "N/A":
            last = last[:19].replace("T", " ")
        st.markdown(f"**Last Login:** {last}")

    st.divider()
    st.subheader("🔑 Change Password")

    with st.form("change_pw_form", clear_on_submit=True):
        old_pw  = st.text_input("Current Password", type="password")
        new_pw  = st.text_input("New Password",     type="password")
        conf_pw = st.text_input("Confirm New Password", type="password")
        submit  = st.form_submit_button("🔑 Change Password", use_container_width=True)

    if submit:
        if new_pw != conf_pw:
            st.error("❌ New passwords do not match.")
            return
        ok, msg = change_password(username, old_pw, new_pw)
        if ok:
            st.success(f"✅ {msg}")
        else:
            st.error(f"❌ {msg}")