"""Import every ``models_*`` subpackage so its decorators register the variants.

Adding a model variant: a new folder ``models/models_<name>/`` (model, loss, sampler and
collate, each registered under the variant name), one import here, one YAML under configs/.
"""

from hale_llm.models import models_autoregressive as _autoregressive  # noqa: F401
from hale_llm.models import models_mtp as _mtp  # noqa: F401
from hale_llm.models import models_looped as _looped  # noqa: F401
from hale_llm.models import models_looped_additive as _looped_additive  # noqa: F401
from hale_llm.models import models_looped_fully_looped as _looped_fully_looped  # noqa: F401
from hale_llm.models import models_looped_ut_act as _looped_ut_act  # noqa: F401
from hale_llm.models import models_looped_huginn as _looped_huginn  # noqa: F401
from hale_llm.models import models_looped_ouro as _looped_ouro  # noqa: F401
from hale_llm.models import models_looped_stars as _looped_stars  # noqa: F401
from hale_llm.models import models_looped_relaxed as _looped_relaxed  # noqa: F401
from hale_llm.models import models_looped_moeut as _looped_moeut  # noqa: F401
from hale_llm.models import models_looped_retrofit as _looped_retrofit  # noqa: F401
from hale_llm.models import models_looped_trm as _looped_trm  # noqa: F401
