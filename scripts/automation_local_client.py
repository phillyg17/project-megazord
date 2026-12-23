"""Process-local retry limits for the offline AutomationBench client."""
import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch
sys.path.insert(0,str(Path.cwd()))
import automationbench.clients as clients
from automationbench.pricing import PricingDatabase
from automationbench.scripts import eval as harness
from openai.types.chat import ChatCompletion
from verifiers.clients.openai_chat_completions_client import OpenAIChatCompletionsClient

# A 200 with empty model output is deterministic. Let the normal validator
# classify it immediately. Keep a single SDK retry for transient HTTP failures.
clients._RETRY_MAX_ATTEMPTS=1
PricingDatabase._fetch_pricing=lambda self:None
class LocalClient(clients.RetryingOpenAIChatCompletionsClient):
    def setup_client(self,config):
        if not config.api_base_url.startswith('http://127.0.0.1:'):
            raise ValueError('Local endpoints only')
        config.max_retries=1
        return super().setup_client(config)
harness.RetryingOpenAIChatCompletionsClient=LocalClient

async def self_test():
    from verifiers.errors import EmptyModelResponseError
    client=LocalClient(harness.ClientConfig(api_base_url='http://127.0.0.1:18154/v1'))
    assert client.client.max_retries==1
    empty=ChatCompletion.model_validate(dict(id='empty',object='chat.completion',created=0,model='it',
        choices=[dict(index=0,finish_reason='stop',message=dict(role='assistant',content=''))]))
    with patch.object(OpenAIChatCompletionsClient,'get_native_response',new=AsyncMock(return_value=empty)) as request:
        reply=await client.get_native_response(prompt=[],model='it',sampling_args={})
        assert request.await_count==1
        try:
            await client.raise_from_native_response(reply)
        except EmptyModelResponseError:
            print('Empty HTTP 200 attempt count = 1, validation retained. SDK retry cap = 1.')
        else:
            raise AssertionError('Empty reply incorrectly accepted')
    await client.client.close()

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        asyncio.run(self_test())
    else:
        if '--no-ensure-complete' not in sys.argv:
            raise ValueError('Automatic task reruns must be disabled')
        harness.main()
