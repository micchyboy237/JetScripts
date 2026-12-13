from jet.libs.llama_cpp.usage.chat_stream_raw import run_chat_stream

input_args = {
    "messages": [
        {"role": "user", "content": "List top 10 ongoing anime today - Dec. 13, 2026"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "GryIHyVhwJTgda3pLAoK9Y1hKAgsCGLV",
                    "type": "function",
                    "function": {
                        "name": "page_assist_web_search",
                        "arguments": '{"query":"top 10 ongoing anime releases December 2026"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": 'No search results found for "top 10 ongoing anime releases December 2026". Try a different query.',
            "tool_call_id": "GryIHyVhwJTgda3pLAoK9Y1hKAgsCGLV",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "sY9kQOQMlOy3SjDtyooAaIHPgcs8z0NR",
                    "type": "function",
                    "function": {
                        "name": "page_assist_web_search",
                        "arguments": '{"query":"new anime series starting December 2026 broadcast schedule"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "Search results for \"new anime series starting December 2026 broadcast schedule\":\n\n[1] komacal.com\nURL: https://komacal.com/en/releases\n## Anime releases December 2026\n\nNew anime and new seasons starting this month, by release date.\n\n[2] www.legit.ng\nURL: https://www.legit.ng/entertainment/tv-shows/1739173-anime-release-schedule-december-2026-whats-watch-it/\nThe anime release schedule for December 2026 is genuinely exciting — a major theatrical debut, a long-awaited comeback season, and a clutch of fall series racing to their finales all land that month. The fall 2026 season has already delivered ***Cyberpunk: Edgerunners*** **season 2,** ***My Happy Marriage*** **season 3**, and ***Bass x Machina***, with *The Apothecary Diaries* movie arriving as December's biggest event. Whether you follow Crunchyroll, [Netflix](https://www.legit.ng/tags/netflix/), or the big screen, something new hits every few days.\n\n![Manga posters in Akihabara](https://cdn.legit.ng/images/720/840c7fc64156d7c8.webp?v=1)\n\nManga posters. Photo: Jon Hicks (modified by author) Source: Getty Images\n\n[3] www.legit.ng\nURL: https://www.legit.ng/entertainment/tv-shows/1739173-anime-release-schedule-december-2026-whats-watch-it/\n](https://www.legit.ng/entertainment/nollywood/1738524-funke-akindele-partners-facebook-takes-upcoming-movie-level/)\n\nThis anime release schedule covers confirmed premieres, returning seasons, and theatrical films landing in December 2026, with dates cross-checked against official studio and streaming platform announcements, [*Anime News Network*](https://www.animenewsnetwork.com/), [*LiveChart.me*](https://www.livechart.me/fall-2026/tv?), and [*AniCue*](https://www.anicue.app/seasons/fall-2026). Additional release information comes from [*Crunchyroll's* Fall 2026](https://www.crunchyroll.com/news/announcements/2026/10/8/the-apothecary-diaries-the-late-ladys-treasure-anime-film-crunchyroll-worldwide-release/) anime lineup and individual title announcements. Dates reflect Japanese broadcast or theatrical premieres, with international simulcast and distribution dates identified separately where confirmed. Information was correct as of 2 November 2026, subject to change.",
            "tool_call_id": "sY9kQOQMlOy3SjDtyooAaIHPgcs8z0NR",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "sZniajWB0DkUyVNzA9L7sbaawJotxAMf",
                    "type": "function",
                    "function": {
                        "name": "page_assist_web_search",
                        "arguments": '{"query":"December 2026 anime new series list Crunchyroll Netflix broadcast"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": 'Search results for "December 2026 anime new series list Crunchyroll Netflix broadcast":\n\n[1] www.whats-on-netflix.com\nURL: https://www.whats-on-netflix.com/news/anime/every-anime-coming-to-netflix-december-2026/\nPicture: Dragon Ball Super: Beerus – TOEI Animation\n\n**There’s not much to report on brand-new anime on Netflix in December 2026. Subscribers can still look forward to watching brand-new weekly episodes of ongoing anime and the second season of *Black Butler*.**\n\nIt’s worth noting the list below is not the full list as more titles may be announced through the remainder of November and into December.\n\nWe also have a preview of anime titles subscribers can look forward to [watching on Netflix in 2027](https://www.whats-on-netflix.com/news/anime/hirayasumi-anime-netflix-january-2027-release/).\n\n---\n\n### New Licensed Anime Coming to Netflix in December 2026\n\n#### Black Butler (Season 2)\n\n**Episodes:** 12 (18 total with 6 OVAs)  \n**Genre:** Action, Mystery, Supernatural | **Runtime:** 24 Minutes  \n**Cast:** Daisuke Ono, Maaya Sakamoto, Jun Fukuyama, Junichi Suwabe, Emiri Katou, Yuuki Kaji  \n**Netflix Release Date:** TBA\n\n[2] www.cbr.com\nURL: https://www.cbr.com/crunchyroll-home-media-release-dates-december-2026/\n[Crunchyroll](http://cbr.com/tag/crunchyroll) is giving fans more than a half-dozen new anime releases this December, including two absolute icons.\n\nCrunchyroll has officially unveiled a new slate of Blu-ray releases coming this December, with *One Piece* and *Trigun Stampede* leading the charge. These are just two of the seven anime titles that will be getting brand-new Blu-ray releases just ahead of the holidays, each of which will be replete with all manner of extras.\n\n![TRIGUN STAMPEDE – Blu-ray SteelBook front cover](https://static0.cbrimages.com/wordpress/wp-content/uploads/2026/09/trigun-stampede-blu-ray-steelbook-front-cover.png?q=49&fit=crop&w=480&dpr=2)\n\nImage via Crunchyroll\n\n![TRIGUN STAMPEDE – Blu-ray SteelBook back cover](https://static0.cbrimages.com/wordpress/wp-content/uploads/2026/09/trigun-stampede-blu-ray-steelbook-back-cover.png?q=49&fit=crop&w=480&dpr=2)\n\nImage via Crunchyroll\n\n[3] www.whats-on-netflix.com\nURL: https://www.whats-on-netflix.com/news/anime/every-anime-coming-to-netflix-december-2026/\n- EVANGELION: 1.11 YOU ARE (NOT) ALONE (2007)\n- EVANGELION: 2.22 YOU CAN (NOT) ADVANCE (2009)\n- EVANGELION: 3.33 YOU CAN (NOT) REDO (2012)\n- EVANGELION: 3.0+1.01 THRICE UPON A TIME (2021)\n\nSet in an alternate near future, fifteen years after a global cataclysm, teenager Shinji Ikari is recruited by his distant father to pilot a giant bio-machine called Evangelion against monstrous beings called Angels. As battles escalate, humanity’s survival collides with psychological trauma, isolation, and existential dread.\n\n---\n\n### Returning Weekly Anime on Netflix in December 2026\n\n#### STEEL BALL RUN Jojo’s Bizarre Adventure\n\n**Episodes:** 11  \n**Genre:** Action, Adventure, Comedy | **Runtime:** 23 minutes  \n**Cast:** Shougo Sakata, Youhei Azakami, Kaito Ishikawa, Rie Takahashi, Tomokazu Sugita  \n**Netflix Finale Date:** December 4, 2026 | **New Episodes:** Fridays\n\nSteel Ball Run is in full swing, and it’s been one of the best and most wonderfully bizarre anime additions on Netflix in 2026.',
            "tool_call_id": "sZniajWB0DkUyVNzA9L7sbaawJotxAMf",
        },
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "page_assist_web_search",
                "description": "Search the internet for up-to-date information. Use this whenever the user asks about recent events, current data, or anything that may not be in your training data. Returns a numbered list of results with URL and snippet. Follow up with `page_assist_web_fetch` when you need the full content of a specific result. Current date: Sun Dec 13 2026.",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "description": "The search query to send to the configured search provider.",
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "page_assist_web_fetch",
                "description": "Fetch the full readable content of a single web page or YouTube transcript by URL. Use this after `page_assist_web_search` when the snippet is not enough, or when the user shares a URL they want analyzed. Content is truncated to the configured maximum context size.",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "format": "uri",
                            "description": "The absolute URL (https://...) of the page to fetch.",
                        }
                    },
                    "required": ["url"],
                    "additionalProperties": False,
                },
            },
        },
    ],
}

result = run_chat_stream(verbose=True, **input_args)

print("Result:")
print(result)
