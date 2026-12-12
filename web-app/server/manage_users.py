"""
Manage LVRA accounts by hand (passwords are typed in hidden and stored only as werkzeug hashes).

Run from the web-app folder (on PythonAnywhere in a Bash console, with the same Python as the web app):

  python server/manage_users.py add cloudy      create an account (also the admin "cloudy")
  python server/manage_users.py password anna   set a new password
  python server/manage_users.py delete anna     delete an account and its photo count
                                                (an account deletion request by email)
  python server/manage_users.py list            list the user names

The accounts are kept in ~/lvra_data/users.json (see accounts.py). After a
change nothing needs restarting: the web app reads the file on every login.
"""

import getpass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import accounts  # noqa: E402

MESSAGES = {
    "BAD_USERNAME": "User name: 4 to 20 characters, English letters a-z and digits only.",
    "BAD_PASSWORD": "Password: at least 8 characters, with at least one digit and one special symbol.",
    "USERNAME_TAKEN": "That user name already exists.",
    "NO_SUCH_USER": "There is no such user.",
}


def ask_password():
    first = getpass.getpass("Password: ")
    second = getpass.getpass("Password again: ")
    if first != second:
        sys.exit("The passwords do not match. Nothing was changed.")
    return first


def main(argv):
    if len(argv) < 1 or argv[0] not in ("add", "password", "delete", "list"):
        sys.exit(__doc__)
    command = argv[0]
    if command == "list":
        users = accounts.list_users()
        print("\n".join(users) if users else "(no accounts yet)")
        print(f"File: {accounts.USERS_FILE}")
        return
    if len(argv) != 2:
        sys.exit(__doc__)
    name = accounts.normalize_username(argv[1])

    if command == "add":
        problem = accounts.username_problem(name)
        if problem:
            sys.exit(MESSAGES[problem])
        problem = accounts.create_user(name, ask_password(), allow_reserved=True)
        if problem:
            sys.exit(MESSAGES[problem])
        role = " (admin)" if name == accounts.ADMIN else ""
        print(f"Account '{name}'{role} created in {accounts.USERS_FILE}")
    elif command == "password":
        if not accounts.user_exists(name):
            sys.exit(MESSAGES["NO_SUCH_USER"])
        problem = accounts.set_password(name, ask_password())
        if problem:
            sys.exit(MESSAGES[problem])
        print(f"Password of '{name}' changed.")
    elif command == "delete":
        answer = input(f"Delete the account '{name}' for good? Type yes: ")
        if answer.strip().lower() != "yes":
            sys.exit("Nothing was changed.")
        problem = accounts.delete_user(name)
        if problem:
            sys.exit(MESSAGES[problem])
        print(f"Account '{name}' deleted.")


if __name__ == "__main__":
    main(sys.argv[1:])
