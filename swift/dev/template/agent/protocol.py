# Copyright (c) ModelScope Contributors. All rights reserved.

import json
from dataclasses import dataclass
from typing import Any, Optional, Union


@dataclass
class Function:
    name: str
    arguments: Optional[Union[str, Any]]

    def __post_init__(self):
        if not isinstance(self.arguments, str):
            self.arguments = json.dumps(self.arguments, ensure_ascii=False)
        self.name = self.name.strip()
        self.arguments = self.arguments.strip()
