"""Compatibility entry for saved PyCharm configurations and imports."""
import sys

import hybrid_search_docs

if __name__ == "__main__":
    hybrid_search_docs.main()
else:
    sys.modules[__name__] = hybrid_search_docs
