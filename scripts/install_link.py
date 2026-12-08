#!/usr/bin/env python3
"""Print a My Home Assistant badge for a public repository."""

import argparse
from urllib.parse import quote, urlsplit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repository_url")
    args = parser.parse_args()
    url = urlsplit(args.repository_url)
    path = url.path.removesuffix("/").removesuffix(".git")
    if url.scheme != "https" or url.netloc != "github.com" or path.count("/") != 2 or url.query:
        parser.error("Pass a public repository URL in the form https://github.com/OWNER/REPO.")
    branch = "#" + url.fragment if url.fragment else ""
    repository = quote("https://github.com" + path + branch, safe="")
    base = "https://my.home-assistant.io"
    image = base + "/badges/supervisor_add_addon_repository.svg"
    destination = base + "/redirect/supervisor_add_addon_repository/?repository_url=" + repository
    print(f"[![Install Bratan AI]({image})]({destination})")


if __name__ == "__main__":
    main()
