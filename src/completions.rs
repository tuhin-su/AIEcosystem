use crate::config_tui::CONFIG_BOOL_KEYS;
use anyhow::{Context, Result};
use std::fs;
use std::path::PathBuf;

pub fn generate_bash_completion() -> String {
    let mut keys: Vec<&str> = CONFIG_BOOL_KEYS.iter().map(|(k, _)| *k).collect();
    keys.extend(["all", "brain.all", "api.all", "log.all"]);
    let keys_joined = keys.join(" ");

    format!(
        r#"_aieco_completions() {{
    local cur prev words cword
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    prev="${{COMP_WORDS[COMP_CWORD-1]}}"

    local subcommands="serve status ls ps debug log brain lora hf minmap pull download import-lora export-model import-model set-primary config enable disable external completions"
    local top_flags="--home --config --hardware-update --register --help --version"
    local config_keys="{keys_joined}"
    local ext_providers="nvidia openrouter anthropic google openai groq together deepseek mistral custom"

    case "$prev" in
        --register)
            COMPREPLY=( $(compgen -W "external $ext_providers" -- "$cur") $(compgen -f -- "$cur") )
            return 0
            ;;
        --config|import-model)
            COMPREPLY=( $(compgen -f -- "$cur") )
            return 0
            ;;
        --home)
            COMPREPLY=( $(compgen -d -- "$cur") )
            return 0
            ;;
        enable|disable)
            local model_keys
            model_keys="$(aieco ls --json 2>/dev/null | sed -n 's/.*"id": *"\([^"]*\)".*/model:\1/p' | tr '\n' ' ')"
            COMPREPLY=( $(compgen -W "$config_keys $model_keys" -- "$cur") )
            return 0
            ;;
        external)
            COMPREPLY=( $(compgen -W "add list models test remove" -- "$cur") )
            return 0
            ;;
        add|models)
            if [[ "${{COMP_WORDS[1]}}" == "external" ]]; then
                COMPREPLY=( $(compgen -W "$ext_providers" -- "$cur") )
                return 0
            fi
            ;;
        test|remove)
            if [[ "${{COMP_WORDS[1]}}" == "external" ]]; then
                local ext_ids
                ext_ids="$(aieco external list --json 2>/dev/null | sed -n 's/.*"id": *"\([^"]*\)".*/\1/p' | tr '\n' ' ')"
                COMPREPLY=( $(compgen -W "$ext_ids" -- "$cur") )
                return 0
            fi
            ;;
        completions)
            COMPREPLY=( $(compgen -W "bash zsh install" -- "$cur") )
            return 0
            ;;
        log)
            COMPREPLY=( $(compgen -W "tail level enable disable status clear" -- "$cur") )
            return 0
            ;;
        hf)
            COMPREPLY=( $(compgen -W "download pull minmap list set-primary" -- "$cur") )
            return 0
            ;;
        lora)
            COMPREPLY=( $(compgen -W "list import pull download" -- "$cur") )
            return 0
            ;;
        brain)
            COMPREPLY=( $(compgen -W "topology prompt mini inspect chat" -- "$cur") )
            return 0
            ;;
        level)
            if [[ "${{COMP_WORDS[1]}}" == "log" ]]; then
                COMPREPLY=( $(compgen -W "1 2 3 4 5 error warn info debug trace" -- "$cur") )
                return 0
            fi
            ;;
        export-model|set-primary)
            local models
            models="$(aieco ls --json 2>/dev/null | sed -n 's/.*"id": *"\([^"]*\)".*/\1/p' | tr '\n' ' ')"
            COMPREPLY=( $(compgen -W "$models" -- "$cur") )
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "$top_flags" -- "$cur") )
        return 0
    fi

    if [[ $COMP_CWORD -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "$subcommands $top_flags" -- "$cur") )
        return 0
    fi
}}

complete -F _aieco_completions aieco
"#
    )
}

pub fn generate_zsh_completion() -> String {
    let mut keys: Vec<&str> = CONFIG_BOOL_KEYS.iter().map(|(k, _)| *k).collect();
    keys.extend(["all", "brain.all", "api.all", "log.all"]);
    let keys_joined = keys.join(" ");

    format!(
        r#"#compdef aieco

_aieco() {{
    local -a subcommands
    subcommands=(
        'serve:Run the background model engine (HTTP API + Brain IPC)'
        'status:Show engine, Brain, API, and model readiness summary'
        'ls:Live inventory of configured and imported models'
        'ps:Live view of running models and GPU/RAM usage'
        'debug:Live debug event stream'
        'log:View or configure the 5-level runtime log system'
        'brain:Inspect hard-coupled Brain topology, mini prompt, or run local chat'
        'lora:List usable/shared LoRAs, import local .safetensors, or pull HF LoRAs'
        'hf:Hugging Face downloader & minimal catalog (owner/repo, primary, default)'
        'minmap:Inspect hf_minmap.toml aliases and install status'
        'pull:Download a model or LoRA from hf_minmap or Hugging Face'
        'config:Interactive TUI to enable/disable config flags'
        'enable:Enable a config flag or all flags'
        'disable:Disable a config flag or all flags'
        'external:Register and manage external API model providers'
        'import-lora:Import and verify a local .safetensors LoRA'
        'export-model:Export a .xz model bundle (weights + metadata)'
        'import-model:Import a .xz model bundle'
        'set-primary:Set an enabled chat model as primary'
        'completions:Generate or install shell completions'
    )

    case "$words[2]" in
        enable|disable)
            local -a model_keys
            model_keys=(${{(f)"$(aieco ls --json 2>/dev/null | sed -n 's/.*"id": *"\([^"]*\)".*/model:\1/p')"}})
            compadd {keys_joined} $model_keys
            return
            ;;
        export-model|set-primary)
            local -a model_ids
            model_ids=(${{(f)"$(aieco ls --json 2>/dev/null | sed -n 's/.*"id": *"\([^"]*\)".*/\1/p')"}})
            compadd $model_ids
            return
            ;;
        hf)
            if (( CURRENT == 3 )); then
                compadd download pull minmap list set-primary
            fi
            return
            ;;
        lora)
            if (( CURRENT == 3 )); then
                compadd list import pull download
            fi
            return
            ;;
        brain)
            if (( CURRENT == 3 )); then
                compadd topology prompt mini inspect chat
            fi
            return
            ;;
        external)
            if (( CURRENT == 3 )); then
                compadd add list models test remove
            elif [[ "$words[3]" == "add" || "$words[3]" == "models" ]]; then
                compadd nvidia openrouter anthropic google openai groq together deepseek mistral custom
            fi
            return
            ;;
        completions)
            compadd bash zsh install
            return
            ;;
        log)
            if (( CURRENT == 3 )); then
                compadd tail level enable disable status clear
            elif [[ "$words[3]" == "level" ]]; then
                compadd 1 2 3 4 5 error warn info debug trace
            fi
            return
            ;;
        import-model)
            _files -g '*.xz'
            return
            ;;
        *)
            case "$words[CURRENT-1]" in
                --register|--config)
                    _files
                    return
                    ;;
                --home)
                    _files -/
                    return
                    ;;
            esac
            compadd --home --config --hardware-update --register --help --version
            _describe 'command' subcommands
            ;;
    esac
}}

compdef _aieco aieco
"#
    )
}

pub fn install_bash_completion() -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME environment variable is not set")?;
    let dir = PathBuf::from(home).join(".local/share/bash-completion/completions");
    fs::create_dir_all(&dir)?;
    let target = dir.join("aieco");
    fs::write(&target, generate_bash_completion())?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completions_include_subcommands_and_config_keys() {
        let bash = generate_bash_completion();
        assert!(bash.contains("complete -F _aieco_completions aieco"));
        assert!(bash.contains("brain.ocr"));
        assert!(bash.contains("api.enabled"));
        assert!(bash.contains("--register"));

        let zsh = generate_zsh_completion();
        assert!(zsh.contains("#compdef aieco"));
        assert!(zsh.contains("brain.image_generation"));
    }
}
