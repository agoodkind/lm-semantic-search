package cli

import (
	"errors"
	"fmt"
	"log/slog"
	"strings"

	"github.com/spf13/cobra"

	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/networkcost"
	"goodkind.io/lm-semantic-search/internal/offlinemodel"
)

const (
	profileArgumentChoices           = "standard|offline|dual"
	modelDownloadNetworkPolicyFlag   = "model-download-network-policy"
	modelDownloadNetworkOverrideFlag = "model-download-network-override"
)

var errSearchProfile = errors.New("--search requires the dual profile")

var errModelRequiresOfflineProfile = errors.New("--model requires the offline or dual profile")

type profileFlagValues struct {
	search, idle    string
	offlineModel    string
	networkPolicy   string
	networkOverride bool
}

func newProfileCmd() *cobra.Command {
	flagValues := &profileFlagValues{
		search:          "",
		idle:            "",
		offlineModel:    "",
		networkPolicy:   "",
		networkOverride: false,
	}
	validModelNames := strings.Join(offlinemodel.Names(), ", ")
	command := &cobra.Command{
		Use:   "profile PROFILE",
		Short: "Select the daemon capability profile",
		Long: strings.Join(
			[]string{
				"Select the daemon capability profile.",
				"",
				argumentsHeading,
				"  PROFILE    The profile to persist: standard, offline or dual",
				"",
				"The --model flag selects the offline embedding model.",
				"Valid offline model names: " + validModelNames + ".",
				"",
				"The running daemon reads the new profile after it restarts.",
			},
			"\n",
		),
		Args:      validateProfileArgs,
		ValidArgs: []string{config.ProfileStandard, config.ProfileOffline, config.ProfileDual},
		Example: strings.Join(
			[]string{
				"  lm-semantic-search profile offline",
				"  lm-semantic-search profile offline --model bge-small",
				"  lm-semantic-search profile standard",
			},
			"\n",
		),
		RunE: func(cmd *cobra.Command, args []string) error {
			profile := args[0]
			if err := validateOfflineModel(profile, flagValues.offlineModel); err != nil {
				return err
			}

			err := validateModelDownloadNetworkPolicy(cmd, flagValues.networkPolicy)
			if err != nil {
				return err
			}

			daemonConfig, err := config.Default()
			if err != nil {
				slog.Error("load daemon config failed", "err", err)

				return fmt.Errorf("load daemon config: %w", err)
			}

			err = persistProfile(daemonConfig.ConfigPath, profile, flagValues)
			if err != nil {
				return err
			}

			if err := persistModelDownloadNetworkFlags(
				cmd,
				daemonConfig.ConfigPath,
				flagValues.networkPolicy,
				flagValues.networkOverride,
			); err != nil {
				return err
			}

			_, err = fmt.Fprintf(
				cmd.OutOrStdout(),
				"Profile set to %s in %s. Restart the daemon to apply it.\n",
				profile,
				daemonConfig.ConfigPath,
			)
			if err != nil {
				slog.Error("write profile result failed", "err", err)

				return fmt.Errorf("write profile result: %w", err)
			}

			return nil
		},
	}
	flagValues.addFlags(command, validModelNames)

	return command
}

func (values *profileFlagValues) addFlags(command *cobra.Command, validModelNames string) {
	command.Flags().StringVar(
		&values.search,
		"search",
		"",
		"Dual profile search mode (milvus-first, milvus, local)",
	)
	command.Flags().StringVar(
		&values.idle,
		"idle-only",
		"",
		"Restrict indexing to idle time (none, milvus, local, both)",
	)
	command.Flags().StringVar(
		&values.offlineModel,
		"model",
		"",
		"offline embedding model ("+validModelNames+")",
	)
	command.Flags().StringVar(
		&values.networkPolicy,
		modelDownloadNetworkPolicyFlag,
		"",
		"Set allow, warn, or defer for embedding model downloads on expensive, "+
			"constrained, or unknown networks. The daemon reads changes without a restart.",
	)
	command.Flags().BoolVar(
		&values.networkOverride,
		modelDownloadNetworkOverrideFlag,
		false,
		"Download the embedding model on every network. "+
			"Set --model-download-network-override=false to clear the configuration override. "+
			"The daemon reads changes without a restart.",
	)
}

func validateModelDownloadNetworkPolicy(cmd *cobra.Command, networkPolicy string) error {
	if !cmd.Flags().Changed(modelDownloadNetworkPolicyFlag) {
		return nil
	}

	if _, err := networkcost.ParsePreference(networkPolicy); err != nil {
		slog.Error(
			"profile.model_download_network_policy.invalid",
			"policy",
			networkPolicy,
			"err",
			err,
		)

		return fmt.Errorf("--%s: %w", modelDownloadNetworkPolicyFlag, err)
	}

	return nil
}

func persistProfile(configPath string, profile string, values *profileFlagValues) error {
	offlineModel := values.offlineModel
	if values.search != "" && profile != config.ProfileDual {
		return errSearchProfile
	}

	if err := config.SetProfileOptions(
		configPath,
		profile,
		config.SearchMode(values.search),
		config.IdleOnly(values.idle),
	); err != nil {
		slog.Error("set daemon profile failed", "path", configPath, "profile", profile, "err", err)

		return fmt.Errorf("set daemon profile: %w", err)
	}

	if err := config.SetOfflineModel(configPath, offlineModel); err != nil {
		slog.Error(
			"set offline embedding model failed",
			"path",
			configPath,
			"model",
			offlineModel,
			"err",
			err,
		)

		return fmt.Errorf("set offline embedding model: %w", err)
	}

	return nil
}

func persistModelDownloadNetworkFlags(
	cmd *cobra.Command,
	configPath string,
	networkPolicy string,
	networkOverride bool,
) error {
	if cmd.Flags().Changed(modelDownloadNetworkPolicyFlag) {
		if err := config.SetModelDownloadNetworkPolicy(configPath, networkPolicy); err != nil {
			slog.Error(
				"profile.model_download_network_policy.set_failed",
				"path",
				configPath,
				"policy",
				networkPolicy,
				"err",
				err,
			)

			return fmt.Errorf("write model download network policy to config file: %w", err)
		}
	}

	if cmd.Flags().Changed(modelDownloadNetworkOverrideFlag) {
		if err := config.SetModelDownloadNetworkOverride(configPath, networkOverride); err != nil {
			slog.Error(
				"profile.model_download_network_override.set_failed",
				"path",
				configPath,
				"override",
				networkOverride,
				"err",
				err,
			)

			return fmt.Errorf("write model download network override to config file: %w", err)
		}
	}

	return nil
}

func validateProfileArgs(_ *cobra.Command, args []string) error {
	if len(args) == 0 {
		return &messageError{
			message: fmt.Sprintf(
				"profile requires a PROFILE argument (%s)",
				profileArgumentChoices,
			),
		}
	}

	if len(args) > 1 {
		extraArguments := strings.Join(args[1:], " ")

		return &messageError{
			message: "profile received too many arguments: " + extraArguments,
		}
	}

	return nil
}

func validateOfflineModel(profile string, model string) error {
	if model == "" {
		return nil
	}

	if profile != config.ProfileOffline && profile != config.ProfileDual {
		return errModelRequiresOfflineProfile
	}

	if _, err := offlinemodel.Resolve(model); err != nil {
		slog.Error("validate offline model failed", "model", model, "err", err)

		return fmt.Errorf("validate offline model: %w", err)
	}

	return nil
}
